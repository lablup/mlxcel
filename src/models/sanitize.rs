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

//! Shared config and weight sanitization helpers.
//!
//! These helpers support both model `load()` implementations and higher-level
//! loading code, so they live beside the model registry but outside
//! `models/mod.rs`.

use memmap2::MmapOptions;
use safetensors::{Dtype as SafeTensorDtype, SafeTensors, tensor::TensorView};
use serde_json::Value;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectiveLoadMode {
    Materialize,
    DeferredMaterialize,
    Borrowed,
}

#[derive(Debug, Default)]
pub(crate) struct Gemma4WeightBacking {
    pub mmaps: Vec<memmap2::Mmap>,
    pub owned_buffers: Vec<Vec<u8>>,
}

fn is_gemma4_model_config(config: &Value) -> bool {
    config.get("model_type").and_then(Value::as_str) == Some("gemma4")
        || config
            .get("text_config")
            .and_then(|text| text.get("model_type"))
            .and_then(Value::as_str)
            == Some("gemma4")
}

/// Whether `config.json` declares any quantization, at the top level or under
/// `text_config`, under either the MLX `quantization` key or the HuggingFace
/// `quantization_config` key. This is the predicate the load-time bf16 -> f16
/// policy keys on: a quantized checkpoint keeps its bf16 side-data.
///
/// The nested `quantization_config` case is what keeps Kimi K3 bf16
/// (issue #1334): its top level has no MLX `quantization` block, and its
/// `text_config.quantization_config` is a compressed-tensors
/// `mxfp4-pack-quantized` declaration (`quant_method: "compressed-tensors"`)
/// rather than an MLX pair, but it is quantization metadata all the same, so
/// the model loads bf16 like every other quantized family instead of having
/// its dense projections converted around uint8 / uint32 expert planes.
pub(crate) fn config_has_quantization_metadata(config: &Value) -> bool {
    fn has_quantization(obj: &Value) -> bool {
        // An explicit `null` is how some exporters spell "not quantized".
        ["quantization", "quantization_config"]
            .iter()
            .any(|key| obj.get(*key).is_some_and(|value| !value.is_null()))
    }

    has_quantization(config) || config.get("text_config").is_some_and(has_quantization)
}

fn is_gemma4_text_weight(name: &str) -> bool {
    name.starts_with("language_model.")
        || name.starts_with("model.")
        || name.starts_with("lm_head.")
}

/// Move a text-only Gemma 4 export under the `language_model.` prefix.
///
/// mlx-lm names the tensors of such an export `model.*` and `lm_head.*`. The
/// Gemma 4 model, the KV-shared-layer strip and the tied-embedding step are
/// written against the multimodal layout, `language_model.model.*`, and a
/// text-only checkpoint used to stop at "Weight not found:
/// language_model.model.embed_tokens.weight". A checkpoint with any
/// `language_model.` tensor is left as it is.
///
/// Used by: [`load_gemma4_text_weights`], [`load_gemma4_text_weights_with_backing`].
fn adopt_gemma4_language_model_prefix(weights: &mut mlxcel_core::weights::WeightMap) {
    if !weights.contains_key("model.embed_tokens.weight")
        || weights
            .keys()
            .any(|name| name.starts_with("language_model."))
    {
        return;
    }
    let names: Vec<String> = weights
        .keys()
        .filter(|name| name.starts_with("model.") || name.starts_with("lm_head."))
        .cloned()
        .collect();
    for name in names {
        if let Some(tensor) = weights.remove(&name) {
            weights.insert(format!("language_model.{name}"), tensor);
        }
    }
}

fn is_gemma4_vlm_weight(name: &str) -> bool {
    is_gemma4_text_weight(name)
        || name.starts_with("vision_tower.")
        || name.starts_with("embed_vision.")
        || name.starts_with("audio_tower.")
        || name.starts_with("embed_audio.")
}

/// Weight filter for the encoder-free `gemma4_unified` architecture.
///
/// Differs from [`is_gemma4_vlm_weight`] by accepting the patch-projector
/// prefix `vision_embedder.` (the unified vision front-end) instead of the ViT
/// `vision_tower.` / Conformer `audio_tower.` towers, which this architecture
/// does not have.
fn is_gemma4_unified_weight(name: &str) -> bool {
    is_gemma4_text_weight(name)
        || name.starts_with("vision_embedder.")
        || name.starts_with("embed_vision.")
        || name.starts_with("embed_audio.")
}

// The F8_E4M3FN byte decoder, shared with the OpenXLA loader through the
// spec crate (issue #4193).
pub(crate) use mlxcel_model_spec::quant::f8_e4m3_to_f32;

/// Encode an f32 into a single F8_E4M3FN byte, round-to-nearest-even.
///
/// Exact inverse of [`f8_e4m3_to_f32`] for every value that function can
/// produce: E4M3 is a subset of f16 which is a subset of f32, so the block
/// scales decoded at load time re-encode to their original bytes bit-for-bit
/// (verified exhaustively in the tests). Used by the direct ModelOpt NVFP4
/// transcode (issue #693) to hand MLX native NVFP4 the checkpoint's own
/// per-block E4M3 scales without folding `weight_scale_2` into them.
///
/// F8_E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa, no infinities, largest
/// finite magnitude 448, NaN = `S.1111.111`. Non-finite and out-of-range inputs
/// saturate to ±448; NaN maps to the canonical NaN byte.
pub(crate) fn f32_to_f8_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign_bit: u8 = if x.is_sign_negative() { 0x80 } else { 0x00 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign_bit;
    }
    // Saturate at or above the largest finite E4M3 value (448.0); E4M3FN has no
    // infinity encoding, and 0x7F/0xFF are NaN.
    if ax >= 448.0 {
        return sign_bit | 0x7E;
    }

    let bits = ax.to_bits();
    let unbiased_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = bits & 0x007F_FFFF;
    let exp_field = unbiased_exp + 7;

    if exp_field >= 1 {
        // Normal E4M3: keep the top 3 mantissa bits, round the dropped 20 bits
        // to nearest, ties to even.
        let mut m3 = mantissa >> 20;
        let rem = mantissa & 0x000F_FFFF;
        let half = 1u32 << 19;
        if rem > half || (rem == half && (m3 & 1) == 1) {
            m3 += 1;
        }
        let mut exp_field = exp_field;
        if m3 == 8 {
            m3 = 0;
            exp_field += 1;
            if exp_field > 15 {
                return sign_bit | 0x7E;
            }
        }
        sign_bit | (((exp_field as u8) & 0xF) << 3) | ((m3 as u8) & 0x7)
    } else {
        // Subnormal E4M3: value = k * 2^-9 with k in 0..=7. Round the full
        // significand (implicit 1 restored) to the 2^-9 grid, ties to even.
        let significand = (1u64 << 23) | mantissa as u64;
        let shift = 14 - unbiased_exp; // unbiased_exp <= -7 here, so shift >= 21
        if shift >= 64 {
            return sign_bit;
        }
        let low = significand & ((1u64 << shift) - 1);
        let mut k = significand >> shift;
        let half = 1u64 << (shift - 1);
        if low > half || (low == half && (k & 1) == 1) {
            k += 1;
        }
        if k == 0 {
            sign_bit
        } else if k >= 8 {
            // Rounded up into the smallest normal (exp_field=1, mantissa=0).
            sign_bit | (1 << 3)
        } else {
            sign_bit | ((k as u8) & 0x7)
        }
    }
}

/// Convert a single F8_E5M2 byte to f32.
///
/// F8_E5M2 format: 1 sign bit, 5 exponent bits (bias=15), 2 mantissa bits.
/// Supports infinity and NaN (all-ones exponent with non-zero mantissa).
fn f8_e5m2_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 2) & 0x1F; // 5-bit exponent
    let mant = bits & 0x3; // 2-bit mantissa

    let f_sign = if sign != 0 { -1.0f32 } else { 1.0f32 };

    if exp == 0x1F {
        // Special values: infinity or NaN
        if mant == 0 {
            return f_sign * f32::INFINITY;
        } else {
            return f32::NAN;
        }
    }

    if exp == 0 {
        // Subnormal: value = (-1)^sign * 2^(1-15) * (mant / 4)
        //                   = (-1)^sign * mant * 2^(-16)
        if mant == 0 {
            return f_sign * 0.0;
        }
        f_sign * (mant as f32) * (2.0f32).powi(-16)
    } else {
        // Normal: value = (-1)^sign * 2^(exp-15) * (1 + mant/4)
        f_sign * (2.0f32).powi(exp as i32 - 15) * (1.0 + mant as f32 / 4.0)
    }
}

// The FP4 E2M1 nibble decoder, shared with the OpenXLA loader through the
// spec crate (issue #4193).
use mlxcel_model_spec::quant::fp4_e2m1_to_f32;

/// Convert f16 bits to f32.
///
/// No longer used by the NVFP4 dequant hot path (the block scales are
/// normalized to F32 via astype before parsing, since the CUDA loader widens
/// F16 to F32 at load time); kept under cfg(test) for its format unit tests.
#[cfg(test)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e = 0i32;
        while m & 0x400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let f32_exp = (127 - 15 + 1 + e) as u32;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
    } else if exp == 0x1F {
        if mant == 0 {
            f32::from_bits((sign << 31) | (0xFF << 23))
        } else {
            f32::NAN
        }
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

/// Remap NVFP4-style weight keys to the MLX-community naming convention.
///
/// ModelOpt NVFP4 Gemma 4 checkpoints nest every tensor under a leading
/// `model.` prefix: the text decoder as `model.language_model.X`, the vision
/// front-end as `model.vision_tower.X` / `model.embed_vision.X`, and (when
/// present) `model.lm_head.X`. The model code expects the MLX-community
/// convention, so this function rewrites:
///
/// - `model.language_model.X` → `language_model.model.X`
/// - `model.vision_tower.X`   → `vision_tower.X`
/// - `model.embed_vision.X`   → `embed_vision.X`
/// - `model.lm_head.X`        → `lm_head.X`
///
/// The `model.vision_tower.` / `model.embed_vision.` strips are what let the
/// gemma4 vision tower and multimodal embedder bind on the NVFP4 path (issue
/// #749); without them the vision front-end stays under the `model.` prefix, so
/// `gemma4_has_vision_weights` misdetects the checkpoint as text-only and
/// `Gemma4VisionModel::from_weights` finds no `vision_tower.*` weights. The
/// vision front-end is unquantized (ModelOpt keeps `model.vision_tower*` /
/// `model.embed_vision*` in `quantization_config.ignore`), so it needs key
/// renaming only, not an NVFP4 transcode; `repack_nvfp4_weights_to_quantized`
/// leaves it alone because those tensors carry no `weight_scale_2` sidecar.
///
/// If no keys matching the nvfp4 pattern (a `model.language_model.` prefix) are
/// found, this is a no-op.
fn normalize_nvfp4_keys(weights: &mut mlxcel_core::weights::WeightMap) {
    // The distinctive marker of a ModelOpt/NVFP4 export is the
    // language-model-under-model nesting; MLX-community checkpoints use the
    // inverse `language_model.model.` order. Detect on that before touching
    // any keys so this stays a no-op on already-converted checkpoints.
    let is_nvfp4_layout = weights
        .keys()
        .any(|k| k.starts_with("model.language_model."));
    if !is_nvfp4_layout {
        return;
    }

    // Collect all key-value pairs that need remapping (text decoder AND vision
    // front-end), then reinsert. Counting the full set here keeps the reported
    // count honest: the vision keys are remapped too, not just the text ones.
    let remappings: Vec<(String, String)> = weights
        .keys()
        .filter_map(|k| {
            let new_key = if let Some(rest) = k.strip_prefix("model.language_model.") {
                format!("language_model.model.{rest}")
            } else if let Some(rest) = k.strip_prefix("model.vision_tower.") {
                format!("vision_tower.{rest}")
            } else if let Some(rest) = k.strip_prefix("model.embed_vision.") {
                format!("embed_vision.{rest}")
            } else {
                // Anything that is not one of these prefixes needs no remapping,
                // and `?` drops it from the collected set.
                let rest = k.strip_prefix("model.lm_head.")?;
                format!("lm_head.{rest}")
            };
            Some((k.clone(), new_key))
        })
        .collect();

    eprintln!(
        "Remapping {} NVFP4-style weight keys to MLX-community convention...",
        remappings.len()
    );

    for (old_key, new_key) in remappings {
        if let Some(arr) = weights.remove(&old_key) {
            weights.insert(new_key, arr);
        }
    }
}

pub(crate) const NVFP4_SOURCE_GROUP_SIZE: usize = 16;
const NVFP4_AFFINE_BITS: i32 = 4;
const NVFP4_NATIVE_BITS: i32 = 4;
const NVFP4_NATIVE_MODE: &str = "nvfp4";

fn positive_i32(value: &Value) -> Option<i32> {
    value
        .as_i64()
        .and_then(|group_size| i32::try_from(group_size).ok())
        .filter(|group_size| *group_size > 0)
}

fn quantization_group_size(config: &Value) -> Option<i32> {
    if let Some(group_size) = config.get("group_size").and_then(positive_i32) {
        return Some(group_size);
    }

    if let Some(group_size) = config
        .get("weights")
        .and_then(|weights| weights.get("group_size"))
        .and_then(positive_i32)
    {
        return Some(group_size);
    }

    config
        .get("config_groups")
        .and_then(Value::as_object)
        .and_then(|groups| groups.values().find_map(quantization_group_size))
}

fn quantization_bits(config: &Value) -> Option<i32> {
    if let Some(bits) = config
        .get("bits")
        .or_else(|| config.get("num_bits"))
        .and_then(positive_i32)
    {
        return Some(bits);
    }

    if let Some(bits) = config.get("weights").and_then(quantization_bits) {
        return Some(bits);
    }

    config
        .get("config_groups")
        .and_then(Value::as_object)
        .and_then(|groups| groups.values().find_map(quantization_bits))
}

fn gemma4_quantization_obj(config: &Value) -> Option<&Value> {
    config
        .get("text_config")
        .and_then(|text| text.get("quantization"))
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| text.get("quantization_config"))
        })
        .or_else(|| config.get("quantization"))
        .or_else(|| config.get("quantization_config"))
}

pub(crate) fn gemma4_configured_group_size(config: Option<&Value>) -> i32 {
    config
        .and_then(gemma4_quantization_obj)
        .and_then(quantization_group_size)
        .unwrap_or(64)
}

pub(crate) fn gemma4_configured_bits(config: Option<&Value>) -> i32 {
    config
        .and_then(gemma4_quantization_obj)
        .and_then(quantization_bits)
        .unwrap_or(4)
}

fn nvfp4_affine_group_size_for_in_dim(in_dim: usize, configured_group_size: i32) -> Option<usize> {
    let preferred = match configured_group_size {
        32 | 64 | 128 => configured_group_size as usize,
        // CUDA uses the native NVFP4 path below. The affine fallback is kept
        // for other backends until they are re-benchmarked independently.
        _ => 64,
    };
    if in_dim.is_multiple_of(preferred) {
        return Some(preferred);
    }
    [32usize, 64, 128]
        .into_iter()
        .find(|group_size| in_dim.is_multiple_of(*group_size))
}

/// Whether to force the dense f16 -> MLX quantize NVFP4 repack instead of the
/// default direct transcode.
///
/// The direct ModelOpt-triplet transcode (issue #693) is the default under
/// CUDA. `MLXCEL_NVFP4_DENSE_REPACK=1` (or `true`/`on`/`yes`, matched
/// case-insensitively) forces the older dense fallback, which is retained for
/// debugging and parity comparison.
fn nvfp4_dense_repack_forced() -> bool {
    matches!(
        std::env::var("MLXCEL_NVFP4_DENSE_REPACK")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_lowercase)
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// Whether to force native-NVFP4 as the target inside the dense debug route.
///
/// `MLXCEL_NVFP4_NATIVE_REPACK=1` (or `true`/`on`/`yes`, matched
/// case-insensitively) was the issue #694 opt-in for the direct native
/// transcode on non-CUDA. Issue #705 makes direct native the default there, so
/// the variable is retained as a compatibility no-op for the direct route and
/// as an explicit selector for the dense f16 -> native NVFP4 debug route when
/// combined with `MLXCEL_NVFP4_DENSE_REPACK=1`.
fn nvfp4_native_repack_forced() -> bool {
    matches!(
        std::env::var("MLXCEL_NVFP4_NATIVE_REPACK")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_lowercase)
            .as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// Which NVFP4 repack path [`repack_nvfp4_weights_to_quantized`] takes.
///
/// - `DirectTranscode`: the ModelOpt triplet is reinterpreted directly into
///   MLX native NVFP4 (issue #693). Bit-exact to the checkpoint, no dense f16
///   matrix is ever materialized.
/// - `DenseNative`: a dense f16 matrix is reconstructed and re-quantized into
///   MLX native NVFP4 (the pre-#693 CUDA behavior). Kept as a debug/parity
///   fallback; re-derives block scales so it drifts slightly from the
///   checkpoint.
/// - `DenseAffine`: a dense f16 matrix is reconstructed and re-quantized into
///   the MLX affine 4-bit format. The default on a backend with no native
///   NVFP4 kernel (issue #1806), and the explicit rollback and comparison path
///   everywhere else via `MLXCEL_NVFP4_DENSE_REPACK=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nvfp4RepackStrategy {
    DirectTranscode,
    DenseNative,
    DenseAffine,
}

/// The NVFP4 load route: which repack path, why, and what happens to a layer
/// that cannot take it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Nvfp4LoadRoute {
    /// The backend the route was decided for; load errors name it.
    backend: mlxcel_core::hardware::GpuBackendKind,
    strategy: Nvfp4RepackStrategy,
    /// Why this route was chosen, for the one-line load log.
    reason: String,
    /// True when the backend cannot run NVFP4 at all, so a layer the route
    /// cannot convert must fail the load (it would otherwise reach the backend
    /// as NVFP4 and abort at the first forward pass). False where a native
    /// NVFP4 kernel exists, which keeps the historical skip-with-a-message.
    conversion_required: bool,
}

/// Pure decision function for the NVFP4 load route, given the backend and the
/// two override env vars. All three call sites in
/// [`repack_nvfp4_weights_to_quantized`] (the log line, the direct-transcode
/// gate, and the dense-path quantize-mode choice) go through this single
/// function so they can never disagree.
///
/// This is the NVFP4 half of the load-time convert-or-reject policy (issue
/// #1806), and the backend's ability comes only from the capability table,
/// [`mlxcel_core::hardware::GpuBackendKind::quant_mode_support`], read for the
/// backend MLX resolved at runtime rather than a build feature.
///
/// Precedence (highest first):
///
/// 1. The capability table. A backend with no native NVFP4 kernel
///    (`ConvertTo(Affine)`; no backend today, ROCm until lablup/mlxcel#2617
///    gave it NVFP4 kernels) always takes `DenseAffine`, whatever
///    the env vars say, because every other route produces a group-16 NVFP4
///    layout that backend cannot run. `MLXCEL_NVFP4_DENSE_REPACK` names this
///    same route, so it keeps working there; `MLXCEL_NVFP4_NATIVE_REPACK` is
///    ignored and the reason says so. An `Unsupported` entry, or a conversion
///    target other than affine, has no route and fails the load.
/// 2. On a backend with native NVFP4, `dense_forced`
///    (`MLXCEL_NVFP4_DENSE_REPACK`) wins over the direct route. It forces the
///    dense f16 repack route; this is the existing debug/parity fallback from
///    issue #693. On CUDA, and elsewhere when `native_forced` is also set, that
///    dense route targets native NVFP4. Otherwise it targets affine 4-bit,
///    preserving the pre-#705 comparison and rollback path.
/// 3. Otherwise the default applies: native direct transcode. This extends the
///    CUDA default to Metal/CPU after the issue #705 prefill recovery.
///
/// Rows 2 and 3 are exactly the pre-#1806 function with the CUDA *build* flag
/// replaced by the CUDA *runtime* backend, so Metal and CUDA choose the same
/// routes they always did. The one input that moves is a CUDA build that finds
/// no device (`GpuBackendKind::None`, running on the CPU): with
/// `MLXCEL_NVFP4_DENSE_REPACK=1` its dense route now targets affine like every
/// other non-CUDA backend instead of native NVFP4. The CPU runs both.
fn nvfp4_repack_strategy(
    backend: mlxcel_core::hardware::GpuBackendKind,
    native_forced: bool,
    dense_forced: bool,
) -> Result<Nvfp4LoadRoute, String> {
    use mlxcel_core::hardware::{GpuBackendKind, QuantMode, QuantModeSupport};
    let name = backend.display_name();
    match backend.quant_mode_support(QuantMode::Nvfp4) {
        QuantModeSupport::Native => {}
        QuantModeSupport::ConvertTo(QuantMode::Affine) => {
            let mut reason = format!(
                "the {name} backend has no native NVFP4 kernel, so the weights are converted \
                 to affine 4-bit at load"
            );
            if native_forced {
                reason.push_str(
                    "; MLXCEL_NVFP4_NATIVE_REPACK is ignored because native NVFP4 cannot run here",
                );
            }
            return Ok(Nvfp4LoadRoute {
                backend,
                strategy: Nvfp4RepackStrategy::DenseAffine,
                reason,
                conversion_required: true,
            });
        }
        QuantModeSupport::ConvertTo(target) => {
            return Err(format!(
                "NVFP4 checkpoint cannot be loaded on the {name} backend: it has no native NVFP4 \
                 kernel, and the capability table names a conversion to {target} that mlxcel does \
                 not implement for NVFP4 (only affine 4-bit is)"
            ));
        }
        QuantModeSupport::Unsupported => {
            return Err(format!(
                "NVFP4 checkpoint cannot be loaded on the {name} backend: NVFP4 is not supported \
                 there and cannot be converted at load. Use an affine-quantized export of the \
                 model, or run it on Metal or CUDA"
            ));
        }
    }

    let dense_targets_native = backend == GpuBackendKind::Cuda;
    let (strategy, reason) = if dense_forced {
        if dense_targets_native || native_forced {
            let why = if dense_targets_native {
                "the CUDA dense target is native NVFP4"
            } else {
                "MLXCEL_NVFP4_NATIVE_REPACK selects the native target"
            };
            (
                Nvfp4RepackStrategy::DenseNative,
                format!("MLXCEL_NVFP4_DENSE_REPACK forces the dense f16 route, and {why}"),
            )
        } else {
            (
                Nvfp4RepackStrategy::DenseAffine,
                "MLXCEL_NVFP4_DENSE_REPACK forces the dense f16 route to affine 4-bit".to_string(),
            )
        }
    } else {
        (
            Nvfp4RepackStrategy::DirectTranscode,
            format!("the {name} backend runs NVFP4 natively; bit-exact transcode (the default)"),
        )
    };
    Ok(Nvfp4LoadRoute {
        backend,
        strategy,
        reason,
        conversion_required: false,
    })
}

/// Reads the runtime backend and both override env vars and resolves the
/// current [`Nvfp4LoadRoute`] via [`nvfp4_repack_strategy`].
fn current_nvfp4_repack_strategy() -> Result<Nvfp4LoadRoute, String> {
    nvfp4_repack_strategy(
        mlxcel_core::hardware::gpu_backend_kind(),
        nvfp4_native_repack_forced(),
        nvfp4_dense_repack_forced(),
    )
}

/// Whether the NVFP4 repack would produce affine 4-bit planes here: a backend
/// with no native NVFP4 kernel, or `MLXCEL_NVFP4_DENSE_REPACK` off CUDA. A
/// family whose layers run only at the native `(16, 4)` pair asks before it
/// repacks, so the refusal comes ahead of the dense conversion.
///
/// Used by: the Qwen4-Exp ModelOpt route
/// (`qwen4_exp::modelopt::repack_expert_triplets`)
pub(crate) fn nvfp4_repack_targets_affine() -> Result<bool, String> {
    Ok(current_nvfp4_repack_strategy()?.strategy == Nvfp4RepackStrategy::DenseAffine)
}

/// Reconstruct the dense `[out_dim, in_dim]` f32 matrix of a ModelOpt NVFP4
/// triplet: `e2m1(nibble) * block_scale * weight_scale_2`, low nibble first.
///
/// This is the dense fallback, and was the default ROCm load path from issue
/// #1806 until ROCm gained NVFP4 kernels (lablup/mlxcel#2617), so rows are
/// split across threads and each 16-element block reads its scale once. Every element is
/// computed with the same expression and order as the historical serial loop,
/// so the output is bit-identical to it. The caller has checked that
/// `weight_bytes` holds `out_dim * in_dim / 2` bytes and `scale_bytes` holds
/// `out_dim * in_dim / 16` little-endian f32 scales.
fn dequantize_modelopt_nvfp4_rows(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    scale2_val: f32,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let group_size = NVFP4_SOURCE_GROUP_SIZE;
    let packed_dim = in_dim / 2;
    let num_groups = in_dim / group_size;
    let mut out = vec![0f32; out_dim * in_dim];
    if out.is_empty() {
        return out;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16);
    let rows_per_thread = out_dim.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in out.chunks_mut(rows_per_thread * in_dim).enumerate() {
            scope.spawn(move || {
                let first_row = chunk_idx * rows_per_thread;
                for (offset, row_out) in chunk.chunks_mut(in_dim).enumerate() {
                    let row = first_row + offset;
                    let row_bytes = &weight_bytes[row * packed_dim..(row + 1) * packed_dim];
                    for group in 0..num_groups {
                        let s = (row * num_groups + group) * 4;
                        let scale_val = f32::from_le_bytes([
                            scale_bytes[s],
                            scale_bytes[s + 1],
                            scale_bytes[s + 2],
                            scale_bytes[s + 3],
                        ]);
                        let base = group * group_size;
                        for col in base..base + group_size {
                            let byte = row_bytes[col / 2];
                            let nibble = if col % 2 == 0 {
                                byte & 0x0F
                            } else {
                                (byte >> 4) & 0x0F
                            };
                            row_out[col] = fp4_e2m1_to_f32(nibble) * scale_val * scale2_val;
                        }
                    }
                }
            });
        }
    });
    out
}

/// A ModelOpt NVFP4 layer the chosen route cannot repack.
///
/// Where the backend runs NVFP4 natively this keeps the historical behavior:
/// print a "Skipping" line and leave the layer as it is. Where it does not
/// (`route.conversion_required`), the layer would reach the backend in a layout
/// it cannot run, so the load fails here with the layer name and the reason
/// (issue #1806).
fn nvfp4_layer_not_repacked(
    route: &Nvfp4LoadRoute,
    prefix: &str,
    reason: &str,
) -> Result<(), String> {
    if route.conversion_required {
        return Err(format!(
            "NVFP4 layer {prefix} cannot be converted to affine 4-bit on the {} backend, which \
             has no native NVFP4 kernel: {reason}. The checkpoint is malformed or uses a layout \
             mlxcel does not convert; use an affine-quantized export of the model, or run it on \
             Metal or CUDA",
            route.backend.display_name(),
        ));
    }
    eprintln!("Skipping NVFP4 repack for {prefix}: {reason}");
    Ok(())
}

/// Whether the W4A4 NVFP4 MLP is on: by default on a CUDA device with a
/// compatible SM100f-family or exact SM100a/SM103a kernel image, and off
/// with `MLXCEL_NVFP4_W4A4_MLP=0`. `MLXCEL_FP4_MODE` overrides the legacy
/// switch. It keeps each ModelOpt projection's static
/// `input_scale` through the repack and routes Gemma 4's decode MLP through
/// `nvfp4_w4a4_gelu_mlp`, the way vLLM and SGLang serve these checkpoints
/// (the static scale is the activation calibration ModelOpt ships for FP4
/// activations). A checkpoint without `input_scale` (MXFP4, or NVFP4 not
/// from ModelOpt) never takes it. Only environment parsing is cached.
pub(crate) fn nvfp4_w4a4_mlp_enabled() -> bool {
    mlp_enabled(mlxcel_core::fp4_runtime::prepare_nvfp4())
}

pub(crate) fn process_mlp_enabled() -> bool {
    mlp_enabled(false)
}

fn mlp_enabled(trial: bool) -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let legacy = *LEGACY.get_or_init(|| {
        w4a4_mlp_legacy_enabled(std::env::var("MLXCEL_NVFP4_W4A4_MLP").ok().as_deref())
    });
    w4a4_mlp_switch_with_global(
        mlxcel_core::fp4_policy::fp4_mode(),
        legacy || trial,
        mlxcel_core::fp4_capability::current_variant_available(
            mlxcel_core::fp4_capability::Fp4KernelVariant::NvGatedMlpSm100Cutlass,
        ),
    )
}

/// [`nvfp4_w4a4_mlp_enabled`]'s switch rule for a capability already validated
/// by the exact target registry.
#[cfg(test)]
pub(crate) fn w4a4_mlp_switch(env: Option<&str>, kernel_available: bool) -> bool {
    w4a4_mlp_switch_with_global(
        mlxcel_core::fp4_policy::Fp4ModeSetting {
            mode: mlxcel_core::fp4_policy::Fp4Mode::Auto,
            source: mlxcel_core::fp4_policy::Fp4ModeSource::Default,
        },
        w4a4_mlp_legacy_enabled(env),
        kernel_available,
    )
}

fn w4a4_mlp_legacy_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

/// Apply the unified policy to the legacy NVFP4 MLP default. The capability
/// input already combines the exact live device, compiled target image and
/// linked entry point; tests supply the corresponding synthetic fact.
///
/// Used by: [`nvfp4_w4a4_mlp_enabled`] and precedence table tests.
pub(crate) fn w4a4_mlp_switch_with_global(
    global: mlxcel_core::fp4_policy::Fp4ModeSetting,
    legacy_w4a4: bool,
    kernel_available: bool,
) -> bool {
    kernel_available && global.apply_to_legacy(legacy_w4a4)
}

/// Whether the native NVFP4 repack keeps `{prefix}.input_scale`: for every
/// linear when the W4A4 MLP is on ([`nvfp4_w4a4_mlp_enabled`], compatible
/// compute capability 10.x image), and for a routed expert's projection when the
/// fused NVFP4 MoE primitive runs (`MLXCEL_FUSED_MOE_NVFP4=w4a4` on 12.x),
/// which quantizes the experts' activations with the layer's largest
/// `input_scale`. Otherwise the key is dropped as before, so with the flag
/// off the weight map is the one the repack always produced.
fn keep_static_input_scale(
    metadata: &crate::models::fp4_metadata::Fp4CheckpointMetadata,
    prefix: &str,
    dense: bool,
    routed: impl FnOnce() -> bool,
) -> Result<bool, String> {
    let numbered_expert = is_numbered_expert_projection(prefix);
    if metadata.is_empty() {
        return Ok(dense || (numbered_expert && routed()));
    }
    use mlxcel_core::fp4_policy::{Fp4ActivationScheme, Fp4Exclusion, Fp4Format, Fp4Operation};
    let operation = if numbered_expert {
        Fp4Operation::RoutedMoe
    } else if prefix.contains(".mlp.") {
        Fp4Operation::GatedMlp
    } else {
        Fp4Operation::Dense
    };
    let projection = metadata.projection(prefix, operation)?;
    if projection.exclusion != Fp4Exclusion::Included
        || projection.weight_format != Some(Fp4Format::NvFp4)
    {
        return Ok(false);
    }
    Ok(match projection.activation {
        Fp4ActivationScheme::Static(Fp4Format::NvFp4) => true,
        // An explicit legacy/global W4A4 request remains an override for a
        // checkpoint whose metadata is weight-only. With every switch unset
        // this is false, so merely retaining metadata cannot enable A4.
        Fp4ActivationScheme::WeightOnly => dense || (numbered_expert && routed()),
        _ => false,
    })
}

/// Read one checkpoint scalar without allowing an FFI item access on a
/// multi-element tensor. Weight tensor scales are required and strictly
/// positive; activation calibration is optional and treats malformed data as
/// unavailable so the projection can stay on W4A16.
fn checkpoint_scalar(
    value: &mlxcel_core::MlxArray,
    key: &str,
    required: bool,
) -> Result<Option<f32>, String> {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    let size = mlxcel_core::array_size(value);
    let dtype = mlxcel_core::array_dtype(value);
    if size != 1 || !matches!(dtype, FLOAT16 | BFLOAT16 | FLOAT32) {
        if required {
            return Err(format!(
                "{key} must be one floating-point tensor scale, got {size} elements with dtype {dtype}"
            ));
        }
        return Ok(None);
    }
    let value = mlxcel_core::astype(value, FLOAT32);
    mlxcel_core::eval(&value);
    let scalar = mlxcel_core::item_f32(&value);
    if !scalar.is_finite() || scalar < 0.0 || (required && scalar == 0.0) {
        if required {
            return Err(format!("{key} must be finite and positive, got {scalar:?}"));
        }
        return Ok(None);
    }
    Ok(Some(scalar))
}

fn prepare_nvfp4_input_scales(
    weights: &mut mlxcel_core::weights::WeightMap,
    prefixes: &[String],
    metadata: &crate::models::fp4_metadata::Fp4CheckpointMetadata,
    dense: bool,
    mut routed: impl FnMut() -> bool,
) -> Result<std::collections::HashSet<String>, String> {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    let zero = mlxcel_core::from_slice_f32(&[0.0], &[1]);
    let mut candidates: Vec<(
        String,
        String,
        mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    )> = Vec::new();
    for prefix in prefixes {
        let key = format!("{prefix}.input_scale");
        let Some(scale) = weights.get(&key) else {
            continue;
        };
        if !keep_static_input_scale(metadata, prefix, dense, &mut routed)?
            || mlxcel_core::array_size(scale) != 1
            || !matches!(
                mlxcel_core::array_dtype(scale),
                FLOAT16 | BFLOAT16 | FLOAT32
            )
        {
            continue;
        }
        let scale = mlxcel_core::astype(scale, FLOAT32);
        let range = if is_numbered_expert_projection(prefix) {
            mlxcel_core::greater_equal(&scale, &zero)
        } else {
            mlxcel_core::greater(&scale, &zero)
        };
        let check = mlxcel_core::all_all(&mlxcel_core::logical_and(
            &mlxcel_core::isfinite(&scale),
            &range,
        ));
        candidates.push((prefix.clone(), key, check));
    }

    let mut usable = std::collections::HashSet::new();
    if !candidates.is_empty() {
        let ptrs: Vec<*const mlxcel_core::MlxArray> = candidates
            .iter()
            .map(|(_, _, check)| check.as_ref().expect("check is non-null") as *const _)
            .collect();
        let checks = mlxcel_core::stack(&ptrs, 0);
        let checks = mlxcel_core::astype(&checks, FLOAT32);
        mlxcel_core::eval(&checks);
        for ((prefix, _, _), valid) in candidates
            .iter()
            .zip(mlxcel_core::utils::array_to_vec_f32(&checks))
        {
            if valid != 0.0 {
                usable.insert(prefix.clone());
            }
        }
    }

    for prefix in prefixes {
        let key = format!("{prefix}.input_scale");
        if usable.contains(prefix) {
            let scale = weights.get(&key).expect("candidate came from this key");
            weights.insert(
                key,
                mlxcel_core::reshape(&mlxcel_core::astype(scale, FLOAT32), &[1]),
            );
        } else {
            weights.remove(&key);
        }
    }
    Ok(usable)
}

/// Validate every native NVFP4 triplet before any plane is bound. Scalar
/// reductions are evaluated in bounded batches, avoiding one device
/// synchronization per expert without materializing full-model masks.
fn validate_nvfp4_triplets(
    weights: &mlxcel_core::weights::WeightMap,
    prefixes: &[String],
) -> Result<(), String> {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32, UINT8};
    let zero = mlxcel_core::from_slice_f32(&[0.0], &[1]);
    let sign_bit = mlxcel_core::from_bytes(&[0x80], &[1], UINT8);
    let mut checks: Vec<(String, mlxcel_core::UniquePtr<mlxcel_core::MlxArray>)> = Vec::new();

    for prefix in prefixes {
        let weight_key = format!("{prefix}.weight");
        let scale_key = format!("{prefix}.weight_scale");
        let scale2_key = format!("{prefix}.weight_scale_2");
        let Some(weight) = weights.get(&weight_key) else {
            // An orphaned tensor-scale key is dropped by the caller.
            continue;
        };
        let scale = weights.get(&scale_key).ok_or_else(|| {
            format!("NVFP4 layer {prefix} has {weight_key} but is missing {scale_key}")
        })?;
        let scale2 = weights.get(&scale2_key).expect("prefix came from this key");

        let shape = mlxcel_core::array_shape(weight);
        let [out, packed] = shape[..] else {
            return Err(format!(
                "{weight_key} must be [out, in / 2], got shape {shape:?}"
            ));
        };
        let block_bytes = (NVFP4_SOURCE_GROUP_SIZE / 2) as i32;
        if out <= 0
            || packed <= 0
            || packed % block_bytes != 0
            || mlxcel_core::array_dtype(weight) != UINT8
        {
            return Err(format!(
                "{weight_key} must be non-empty packed uint8 NVFP4 with in divisible by {NVFP4_SOURCE_GROUP_SIZE}, got shape {shape:?} and dtype {}",
                mlxcel_core::array_dtype(weight)
            ));
        }
        let scale_shape = mlxcel_core::array_shape(scale);
        let expected_scale = [out, packed / block_bytes];
        let scale_dtype = mlxcel_core::array_dtype(scale);
        if scale_shape != expected_scale
            || !matches!(scale_dtype, UINT8 | FLOAT16 | BFLOAT16 | FLOAT32)
        {
            return Err(format!(
                "{scale_key} must have shape {expected_scale:?} and E4M3 bytes or float dtype, got {scale_shape:?} and {scale_dtype}"
            ));
        }
        let scale2_dtype = mlxcel_core::array_dtype(scale2);
        if mlxcel_core::array_size(scale2) != 1
            || !matches!(scale2_dtype, FLOAT16 | BFLOAT16 | FLOAT32)
        {
            return Err(format!(
                "{scale2_key} must be one floating-point tensor scale, got {} elements with dtype {scale2_dtype}",
                mlxcel_core::array_size(scale2)
            ));
        }

        let block_check = if scale_dtype == UINT8 {
            // E4M3 block scales are magnitudes. Codes below the sign bit are
            // finite and non-negative; 0x7f is NaN and must be excluded too.
            let below_sign = mlxcel_core::less(scale, &sign_bit);
            let nan = mlxcel_core::from_bytes(&[0x7f], &[1], UINT8);
            mlxcel_core::all_all(&mlxcel_core::logical_and(
                &below_sign,
                &mlxcel_core::not_equal(scale, &nan),
            ))
        } else {
            let scale = mlxcel_core::astype(scale, FLOAT32);
            mlxcel_core::all_all(&mlxcel_core::logical_and(
                &mlxcel_core::isfinite(&scale),
                &mlxcel_core::greater_equal(&scale, &zero),
            ))
        };
        checks.push((scale_key, block_check));

        let scale2 = mlxcel_core::astype(scale2, FLOAT32);
        let tensor_check = mlxcel_core::all_all(&mlxcel_core::logical_and(
            &mlxcel_core::isfinite(&scale2),
            &mlxcel_core::greater(&scale2, &zero),
        ));
        checks.push((scale2_key, tensor_check));
    }

    if checks.is_empty() {
        return Ok(());
    }
    // A whole large MoE can have thousands of scale planes. Evaluate a
    // bounded number of reductions at a time so MLX never materializes the
    // finite/range masks for the complete expert bank concurrently.
    const CHECKS_PER_BATCH: usize = 32;
    for batch in checks.chunks(CHECKS_PER_BATCH) {
        let ptrs: Vec<*const mlxcel_core::MlxArray> = batch
            .iter()
            .map(|(_, check)| check.as_ref().expect("check is non-null") as *const _)
            .collect();
        let stacked = mlxcel_core::stack(&ptrs, 0);
        let all = mlxcel_core::all_all(&stacked);
        mlxcel_core::eval(&all);
        if mlxcel_core::item_bool(&all) {
            continue;
        }
        for (key, check) in batch {
            if !mlxcel_core::item_bool(check) {
                return Err(format!(
                    "{key} contains an invalid FP4 scale (tensor scales must be finite and positive; block scales may be zero but must be finite)"
                ));
            }
        }
    }
    Ok(())
}

/// Whether `prefix` names one numbered expert's projection,
/// `….experts.{e}.{gate_proj|up_proj|down_proj|w1|w2|w3}`.
pub(crate) fn is_numbered_expert_projection(prefix: &str) -> bool {
    let mut parts = prefix.rsplit('.');
    let (Some(proj), Some(index), Some(container)) = (parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    matches!(
        proj,
        "gate_proj" | "up_proj" | "down_proj" | "w1" | "w2" | "w3"
    ) && !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit())
        && container == "experts"
}

/// The static activation scale of one expert projection stack: the largest
/// `input_scale` over the layer's experts, the way vLLM serves these
/// checkpoints. An expert the calibration never routed to carries `0`, which
/// the maximum skips. Non-finite or negative calibration, and an all-zero
/// bank, are unavailable rather than being hidden by `f32::max`.
pub(crate) fn layer_input_scale_max(values: &[f32]) -> Option<f32> {
    if values.is_empty()
        || values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return None;
    }
    values
        .iter()
        .copied()
        .reduce(f32::max)
        .filter(|value| *value > 0.0)
}

/// Move the per-expert `{experts_root}.{e}.{src_proj}.input_scale` scalars
/// out of `weights` and store their maximum ([`layer_input_scale_max`]) as a
/// `[1]` f32 under `{stacked_prefix}.input_scale`. Nothing is stored when an
/// expert lacks the scalar, and the fused primitive then declines the layer.
/// Runs before [`crate::models::switch_layers::drain_expert_bank`],
/// whose loop ends at the first expert without a `weight`.
///
/// Used by: [`stack_gemma4_per_expert_planes`] when the fused NVFP4 MoE
/// primitive runs
pub(crate) fn stack_expert_input_scale_max(
    weights: &mut mlxcel_core::weights::WeightMap,
    experts_root: &str,
    src_proj: &str,
    stacked_prefix: &str,
) {
    use mlxcel_core::dtype::{BFLOAT16, FLOAT16, FLOAT32};
    let mut scales = Vec::new();
    let mut every_expert = true;
    let mut expert = 0;
    while weights.contains_key(&format!("{experts_root}.{expert}.{src_proj}.weight")) {
        match weights.remove(&format!("{experts_root}.{expert}.{src_proj}.input_scale")) {
            Some(scale)
                if mlxcel_core::array_size(&scale) == 1
                    && matches!(
                        mlxcel_core::array_dtype(&scale),
                        FLOAT16 | BFLOAT16 | FLOAT32
                    ) =>
            {
                scales.push(mlxcel_core::reshape(
                    &mlxcel_core::astype(&scale, FLOAT32),
                    &[1],
                ));
            }
            Some(_) => every_expert = false,
            None => every_expert = false,
        }
        expert += 1;
    }
    if !every_expert {
        return;
    }
    let refs: Vec<&mlxcel_core::MlxArray> = scales
        .iter()
        .map(|scale| scale.as_ref().expect("scale is non-null"))
        .collect();
    let bank = mlxcel_core::concatenate_many(&refs, 0);
    mlxcel_core::eval(&bank);
    let values = mlxcel_core::utils::array_to_vec_f32(&bank);
    if let Some(max) = layer_input_scale_max(&values) {
        weights.insert(
            format!("{stacked_prefix}.input_scale"),
            mlxcel_core::from_slice_f32(&[max], &[1]),
        );
    }
}

/// Repack ModelOpt NVFP4-packed weights to an MLX quantized layout in-place.
///
/// Detects weight groups by the presence of `{prefix}.weight_scale_2` keys.
/// Where the backend runs NVFP4 natively, the default is a direct triplet
/// transcode (issues #693/#705): the packed FP4 U8 bytes reinterpret to MLX
/// native NVFP4 U32 words, the per-block E4M3 scales are preserved verbatim,
/// and `weight_scale_2` is kept as a per-linear global-scale sidecar. This
/// never materializes a dense f16 matrix and is bit-exact to the checkpoint.
/// `MLXCEL_NVFP4_DENSE_REPACK=1` forces the older dense f16 fallback. Off CUDA,
/// that dense fallback targets affine 4-bit unless `MLXCEL_NVFP4_NATIVE_REPACK=1`
/// is also set. Where the backend has no native NVFP4 kernel (none today), every
/// layer is converted to affine 4-bit and a layer that cannot be converted
/// fails the load (issue #1806). See [`nvfp4_repack_strategy`] for the exact
/// precedence.
///
/// After repacking the auxiliary keys `weight_scale` and `weight_scale_2` are
/// removed from the weight map. A declared, valid static `input_scale` is
/// normalized and retained; every other activation sidecar is removed. The
/// direct path additionally emits a `{prefix}.global_scale` sidecar.
///
/// Used by: [`sanitize_modelopt_nvfp4_weights`], and the Qwen4-Exp ModelOpt
/// route (`qwen4_exp::modelopt::repack_expert_triplets`), which owns its key
/// canonicalization and so calls the repack without `normalize_nvfp4_keys`
pub(crate) fn repack_nvfp4_weights_to_quantized(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
) -> Result<(), String> {
    if !weights.keys().any(|k| k.ends_with(".weight_scale_2")) {
        return Ok(());
    }
    let route = current_nvfp4_repack_strategy()?;
    repack_nvfp4_weights_with_route(weights, config, &route)
}

/// [`repack_nvfp4_weights_to_quantized`] with the route already decided, so
/// tests can drive the conversion route (and its load errors) on any host.
fn repack_nvfp4_weights_with_route(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
    route: &Nvfp4LoadRoute,
) -> Result<(), String> {
    // Collect prefixes first to avoid borrowing conflicts during mutation.
    let mut fp4_prefixes: Vec<String> = weights
        .keys()
        .filter(|k| k.ends_with(".weight_scale_2"))
        .map(|k| k.strip_suffix(".weight_scale_2").unwrap().to_string())
        .collect();

    if fp4_prefixes.is_empty() {
        return Ok(());
    }
    // Report the same invalid tensor across processes even when several
    // experts are malformed and the weight map has a different hash seed.
    fp4_prefixes.sort_unstable();
    validate_nvfp4_triplets(weights, &fp4_prefixes)?;
    let metadata = crate::models::fp4_metadata::Fp4CheckpointMetadata::from_config(config)?;

    // Scope the device probe to this repack. Dense-only loads never ask
    // about the routed backend, even when an expert override is present.
    let keep_dense = nvfp4_w4a4_mlp_enabled();
    let keep_routed = std::cell::LazyCell::new(|| {
        crate::models::switch_layers::fused_moe_nvfp4_backend()
            != crate::models::switch_layers::FusedMoeNvfp4Backend::None
    });
    let keep_input_scales =
        prepare_nvfp4_input_scales(weights, &fp4_prefixes, &metadata, keep_dense, || {
            *keep_routed
        })?;
    let strategy = route.strategy;
    let target = match strategy {
        Nvfp4RepackStrategy::DirectTranscode => "MLX native NVFP4 via direct triplet transcode",
        Nvfp4RepackStrategy::DenseNative => "MLX native NVFP4 via dense f16 requantize",
        Nvfp4RepackStrategy::DenseAffine => "MLX affine 4-bit via dense f16 requantize",
    };
    // One line per load: source mode, chosen route, reason (issue #1806).
    eprintln!(
        "Repacking {} ModelOpt NVFP4 weight groups (source mode nvfp4) to {target}: {}",
        fp4_prefixes.len(),
        route.reason,
    );

    // Where the repack spends its time, reported once per load at debug
    // level (`RUST_LOG=mlxcel::models::sanitize=debug`, issue #3458).
    let mut profile = Nvfp4RepackProfile::default();
    let repack_start = std::time::Instant::now();
    let layers = fp4_prefixes.len();

    for prefix in fp4_prefixes {
        let weight_key = format!("{prefix}.weight");
        let scale_key = format!("{prefix}.weight_scale");
        let scale2_key = format!("{prefix}.weight_scale_2");
        let input_scale_key = format!("{prefix}.input_scale");
        let repacked_scales_key = format!("{prefix}.scales");
        let repacked_biases_key = format!("{prefix}.biases");
        let global_scale_key = format!("{prefix}.global_scale");

        // Verify all required keys exist before proceeding.
        if !weights.contains_key(&weight_key) || !weights.contains_key(&scale_key) {
            // A packed weight with no block scales cannot be converted; with
            // no weight at all there is nothing to run, so the orphaned scale2
            // key is simply dropped.
            if weights.contains_key(&weight_key) {
                nvfp4_layer_not_repacked(route, &prefix, &format!("{scale_key} is missing"))?;
            }
            weights.remove(&scale2_key);
            continue;
        }

        // Invalid or undeclared activation calibration was removed in one
        // batched validation pass above. Weight validation is always fatal;
        // activation calibration is optional and leaves W4A16 usable.
        let keep_input_scale = keep_input_scales.contains(&prefix);

        // The checkpoint's own planes, reinterpreted on the device with no
        // host copy, when the triplet is in the canonical layout (#3458).
        // Any other layout takes the host transcode below, which names what
        // is wrong with it.
        if strategy == Nvfp4RepackStrategy::DirectTranscode
            && let Some((weight_u32, scales_u8, global_scale)) = nvfp4_device_transcode(
                weights.get(&weight_key).unwrap(),
                weights.get(&scale_key).unwrap(),
                weights.get(&scale2_key).unwrap(),
            )
        {
            // Materialized here, as the host transcode does, so the planes
            // are ready when the load returns instead of at the first token.
            let phase = std::time::Instant::now();
            let ptrs: Vec<*const mlxcel_core::MlxArray> = [&weight_u32, &scales_u8, &global_scale]
                .into_iter()
                .map(|arr| arr.as_ref().unwrap() as *const mlxcel_core::MlxArray)
                .collect();
            // SAFETY: the three pointers borrow arrays that live until the
            // inserts below.
            unsafe { mlxcel_core::eval_all(&ptrs) };
            profile.device_eval += phase.elapsed();
            weights.insert(weight_key, weight_u32);
            weights.insert(repacked_scales_key, scales_u8);
            weights.insert(global_scale_key, global_scale);
            weights.remove(&repacked_biases_key);
            weights.remove(&scale_key);
            weights.remove(&scale2_key);
            // The opt-in W4A4 MLP and the fused NVFP4 MoE primitive quantize
            // activations with the checkpoint's static input scale, so it
            // stays in the map for those paths.
            if !keep_input_scale {
                weights.remove(&input_scale_key);
            }
            profile.device_transcoded += 1;
            continue;
        }

        let (
            weight_shape,
            weight_dtype,
            scale_shape,
            weight_bytes,
            scale_bytes,
            scale2_size,
            scale2_val,
        ) = {
            let weight_arr = weights.get(&weight_key).unwrap();
            let scale_arr = weights.get(&scale_key).unwrap();
            let scale2_arr = weights.get(&scale2_key).unwrap();

            let phase = std::time::Instant::now();
            mlxcel_core::eval(weight_arr);
            mlxcel_core::eval(scale2_arr);

            let weight_shape = mlxcel_core::array_shape(weight_arr);
            let weight_dtype = mlxcel_core::array_dtype(weight_arr);
            let scale_shape = mlxcel_core::array_shape(scale_arr);
            let weight_bytes = mlxcel_core::array_to_raw_bytes(weight_arr);
            profile.weight_host_copy += phase.elapsed();
            let phase = std::time::Instant::now();
            // The checkpoint stores the block scales as F8_E4M3; the Gemma 4
            // loader decodes them to f16 at load time (MLX has no native float8
            // dtype). Normalize to F32 before the raw-byte parse below so both
            // the dense reconstruction and the direct transcode's E4M3
            // re-encode read the same decoded scale values regardless of the
            // load-time dtype.
            //
            // MLX's own safetensors loader, which every family but Gemma 4
            // reads through, has no float8 dtype either and hands F8_E4M3 back
            // as its raw `uint8` bytes (issue #2351). A numeric cast would read
            // those bytes as the integers 0..255, so they are decoded here.
            let scale_bytes = if mlxcel_core::array_dtype(scale_arr) == mlxcel_core::dtype::UINT8 {
                mlxcel_core::eval(scale_arr);
                mlxcel_core::array_to_raw_bytes(scale_arr)
                    .into_iter()
                    .flat_map(|b| f8_e4m3_to_f32(b).to_le_bytes())
                    .collect()
            } else {
                let scale_f32_arr = mlxcel_core::astype(scale_arr, mlxcel_core::dtype::FLOAT32);
                mlxcel_core::eval(&scale_f32_arr);
                mlxcel_core::array_to_raw_bytes(&scale_f32_arr)
            };

            profile.scale_decode += phase.elapsed();

            // `weight_scale_2` must be a single-element per-tensor scalar
            // (ModelOpt's convention). `item_f32` reinterprets the buffer
            // without checking cardinality, so a malformed multi-element or
            // wrong-shape tensor would throw across the FFI boundary instead
            // of failing gracefully like the shape guards below. Compute the
            // size here and defer the item read until after validation.
            let scale2_size = mlxcel_core::array_size(scale2_arr);
            let scale2_val = if scale2_size == 1 {
                Some(mlxcel_core::item_f32(scale2_arr))
            } else {
                None
            };

            (
                weight_shape,
                weight_dtype,
                scale_shape,
                weight_bytes,
                scale_bytes,
                scale2_size,
                scale2_val,
            )
        };

        let Some(scale2_val) = scale2_val else {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!(
                    "{scale2_key} has {scale2_size} elements (expected a single-element scalar \
                     weight_scale_2)"
                ),
            )?;
            weights.remove(&scale2_key);
            continue;
        };

        // Validate weight tensor is 2-D with positive dimensions.
        if weight_shape.len() < 2 {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!("weight tensor is {}-D (expected 2-D)", weight_shape.len()),
            )?;
            weights.remove(&scale2_key);
            continue;
        }
        if weight_shape[0] <= 0 || weight_shape[1] <= 0 {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!(
                    "non-positive dimensions [{}, {}]",
                    weight_shape[0], weight_shape[1]
                ),
            )?;
            weights.remove(&scale2_key);
            continue;
        }

        // weight_shape = [out_dim, in_dim/2] (packed U8 — 2 FP4 nibbles per byte)
        let out_dim = weight_shape[0] as usize;
        let packed_dim = weight_shape[1] as usize; // in_dim / 2
        let in_dim = packed_dim * 2;

        let group_size: usize = NVFP4_SOURCE_GROUP_SIZE;

        // in_dim must be a multiple of group_size for scale indexing to be valid.
        if !in_dim.is_multiple_of(group_size) {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!("in_dim {in_dim} is not a multiple of source group_size {group_size}"),
            )?;
            weights.remove(&scale2_key);
            continue;
        }
        let num_groups = in_dim / group_size;

        // Where the layer must be converted, a layout the conversion would
        // misread fails the load instead of being turned into wrong weights.
        // The native route keeps its historical, looser checks.
        if route.conversion_required {
            let problem = if weight_shape.len() != 2 {
                Some(format!(
                    "weight tensor is {}-D (expected 2-D)",
                    weight_shape.len()
                ))
            } else if weight_dtype != mlxcel_core::dtype::UINT8 {
                Some(format!(
                    "weight dtype {weight_dtype} is not packed U8 FP4 nibbles"
                ))
            } else if scale_shape != [out_dim as i32, num_groups as i32] {
                Some(format!(
                    "weight_scale shape {scale_shape:?} is not [{out_dim}, {num_groups}]"
                ))
            } else if i32::try_from(in_dim).is_err() {
                Some(format!("in_dim {in_dim} does not fit an MLX shape"))
            } else {
                None
            };
            if let Some(problem) = problem {
                nvfp4_layer_not_repacked(route, &prefix, &problem)?;
                weights.remove(&scale2_key);
                continue;
            }
        }

        // Validate raw byte buffer lengths match expected sizes before indexing.
        let expected_weight_bytes = out_dim * packed_dim;
        let expected_scale_bytes = out_dim * num_groups * 4; // F32 = 4 bytes each
        if weight_bytes.len() < expected_weight_bytes {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!(
                    "weight_bytes length {} < expected {expected_weight_bytes}",
                    weight_bytes.len()
                ),
            )?;
            weights.remove(&scale2_key);
            continue;
        }
        if scale_bytes.len() < expected_scale_bytes {
            nvfp4_layer_not_repacked(
                route,
                &prefix,
                &format!(
                    "scale_bytes length {} < expected {expected_scale_bytes}",
                    scale_bytes.len()
                ),
            )?;
            weights.remove(&scale2_key);
            continue;
        }

        // Direct transcode (issues #693/#705): the default path on every
        // backend after the native-NVFP4 prefill gap was reduced. It
        // rewrites the ModelOpt triplet into MLX native NVFP4 without ever
        // materializing a dense f16 [out, in] matrix, and it is bit-exact to
        // the checkpoint (the dense f16 -> MLX quantize fallback re-derives
        // block scales and drifts). Set MLXCEL_NVFP4_DENSE_REPACK=1 to force
        // the dense fallback on any build.
        if strategy == Nvfp4RepackStrategy::DirectTranscode {
            // Weight: the packed FP4 U8 bytes reinterpret directly as
            // little-endian U32. ModelOpt stores two E2M1 nibbles per byte, low
            // nibble first; reading four consecutive bytes little-endian yields
            // exactly MLX native NVFP4's eight-nibbles-per-u32 order (element 0
            // in bits 0-3, element 1 in bits 4-7, and so on). packed_dim is a
            // multiple of 4 because in_dim is a multiple of the source
            // group_size (16), so no padding is needed.
            //
            // SAFETY: `from_bytes(..., UINT32)` reinterprets the slice's raw
            // pointer as `const uint32_t*` on the C++ side
            // (`mlx_cxx_bridge.cpp::from_bytes`, case UINT32); reading through
            // a misaligned `uint32_t*` is undefined behavior on some targets
            // (mirrors the alignment note on `from_bytes_f16`'s bf16 path).
            // `weight_bytes` is a `Vec<u8>` this function allocates itself
            // (via `array_to_raw_bytes` above), so unlike a memory-mapped
            // safetensors tensor its alignment is whatever the global
            // allocator happens to return for a `u8` element type, not
            // guaranteed to be a multiple of 4. Guard the rare misaligned
            // case by decoding through a real `&[u32]` slice instead
            // (`from_slice_u32`), which the Rust allocator does guarantee is
            // 4-byte aligned.
            let u32_cols = packed_dim / 4;
            let weight_u32 = if (weight_bytes.as_ptr() as usize).is_multiple_of(4) {
                mlxcel_core::from_bytes(
                    &weight_bytes,
                    &[out_dim as i32, u32_cols as i32],
                    mlxcel_core::dtype::UINT32,
                )
            } else {
                let word_count = out_dim * u32_cols;
                let words: Vec<u32> = weight_bytes[..word_count * 4]
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                mlxcel_core::from_slice_u32(&words, &[out_dim as i32, u32_cols as i32])
            };

            // Scales: re-encode the block scales (decoded to f32 above by the
            // load-time F8_E4M3 -> f16 conversion) back to their original E4M3
            // bytes. The decode is lossless, so this recovers the checkpoint's
            // exact per-block scale for MLX native NVFP4 without folding
            // weight_scale_2 into it.
            let phase = std::time::Instant::now();
            let mut e4m3_bytes = Vec::with_capacity(out_dim * num_groups);
            for i in 0..(out_dim * num_groups) {
                let base = i * 4;
                let v = f32::from_le_bytes([
                    scale_bytes[base],
                    scale_bytes[base + 1],
                    scale_bytes[base + 2],
                    scale_bytes[base + 3],
                ]);
                e4m3_bytes.push(f32_to_f8_e4m3(v));
            }
            let scales_u8 = mlxcel_core::from_bytes(
                &e4m3_bytes,
                &[out_dim as i32, num_groups as i32],
                mlxcel_core::dtype::UINT8,
            );
            profile.scale_reencode += phase.elapsed();

            // Global-scale sidecar: the single per-tensor weight_scale_2, kept
            // as an f32 scalar and applied as a scalar multiply on the linear
            // output (see QuantizedWeight::apply_global_scale).
            let global_scale = mlxcel_core::from_slice_f32(&[scale2_val], &[1]);

            let ptrs: Vec<*const mlxcel_core::MlxArray> = [&weight_u32, &scales_u8, &global_scale]
                .into_iter()
                .map(|arr| arr.as_ref().unwrap() as *const mlxcel_core::MlxArray)
                .collect();
            unsafe { mlxcel_core::eval_all(&ptrs) };

            weights.insert(weight_key, weight_u32);
            weights.insert(repacked_scales_key, scales_u8);
            weights.insert(global_scale_key, global_scale);
            // Native NVFP4 has no affine biases; make sure a stale one cannot
            // linger from a previous load.
            weights.remove(&repacked_biases_key);
            weights.remove(&scale_key);
            weights.remove(&scale2_key);
            if !keep_input_scale {
                weights.remove(&input_scale_key); // may not exist; remove is a no-op then
            }
            profile.host_transcoded += 1;
            continue;
        }

        // The affine target group size depends only on in_dim, so an
        // incompatible layer is refused before any dense work is paid for.
        let affine_group_size = if strategy == Nvfp4RepackStrategy::DenseAffine {
            let configured_group_size = gemma4_configured_group_size(config);
            let Some(group) = nvfp4_affine_group_size_for_in_dim(in_dim, configured_group_size)
            else {
                nvfp4_layer_not_repacked(
                    route,
                    &prefix,
                    &format!("in_dim {in_dim} is not compatible with affine group sizes 32/64/128"),
                )?;
                weights.remove(&scale2_key);
                continue;
            };
            Some(group)
        } else {
            None
        };

        let dequant_f32 = dequantize_modelopt_nvfp4_rows(
            &weight_bytes,
            &scale_bytes,
            scale2_val,
            out_dim,
            in_dim,
        );
        drop(weight_bytes);
        drop(scale_bytes);

        // Create a temporary f16 array with shape [out_dim, in_dim], then
        // repack it immediately so downstream linears stay on
        // quantized_matmul instead of dense f16 matmul. The host buffer and
        // the f32 array are released as soon as the f16 copy exists, which
        // keeps the per-layer peak to one f32 copy plus the f16 matrix.
        let new_shape = vec![out_dim as i32, in_dim as i32];
        let new_arr = mlxcel_core::from_slice_f32(&dequant_f32, &new_shape);
        drop(dequant_f32);
        let dense_f16 = mlxcel_core::astype(&new_arr, mlxcel_core::dtype::FLOAT16);
        mlxcel_core::eval(&dense_f16);
        drop(new_arr);
        // Reached only when `strategy` is `DenseNative` or `DenseAffine` (the
        // `DirectTranscode` branch above always `continue`s), so this matches
        // on the same `strategy` value the direct-transcode gate used.
        let quantized = match affine_group_size {
            None => mlxcel_core::quantize_weights_with_mode(
                &dense_f16,
                NVFP4_SOURCE_GROUP_SIZE as i32,
                NVFP4_NATIVE_BITS,
                NVFP4_NATIVE_MODE,
            ),
            Some(group) => {
                mlxcel_core::quantize_weights(&dense_f16, group as i32, NVFP4_AFFINE_BITS)
            }
        };
        let quantized_weight = mlxcel_core::quantized_weights_w(&quantized);
        let quantized_scales = mlxcel_core::quantized_weights_scales(&quantized);
        let quantized_biases = mlxcel_core::quantized_weights_biases(&quantized);

        let ptrs: Vec<*const mlxcel_core::MlxArray> =
            [&quantized_weight, &quantized_scales, &quantized_biases]
                .into_iter()
                .filter_map(|arr| arr.as_ref().map(|arr| arr as *const mlxcel_core::MlxArray))
                .collect();
        if !ptrs.is_empty() {
            unsafe { mlxcel_core::eval_all(&ptrs) };
        }

        // Replace the ModelOpt NVFP4 packed triplet with the MLX quantized tensors.
        weights.insert(weight_key, quantized_weight);
        weights.insert(repacked_scales_key, quantized_scales);
        if mlxcel_core::quantized_weights_has_biases(&quantized) {
            weights.insert(repacked_biases_key, quantized_biases);
        } else {
            weights.remove(&repacked_biases_key);
        }
        weights.remove(&scale_key);
        weights.remove(&scale2_key);
        if !keep_input_scale {
            weights.remove(&input_scale_key); // may not exist; remove is a no-op then
        }
    }
    profile.report(layers, repack_start.elapsed());
    Ok(())
}

/// The direct ModelOpt NVFP4 transcode of one triplet without a host copy
/// (issue #3458): `(weight, scales, global_scale)` in MLX's native NVFP4
/// layout, or `None` when the triplet is not in the canonical layout.
///
/// The host transcode read every packed weight to a host buffer, decoded the
/// E4M3 block scales to f32 and encoded them back to the bytes they started
/// as, which took about 70 s for the 9538 triplets of Raon-1 mini. MLX's
/// safetensors reader hands `F8_E4M3` back as its raw `uint8` bytes, so the
/// scales are already the plane MLX reads and are passed through unchanged;
/// the packed weight is viewed as little-endian `uint32` on the device (two
/// E2M1 nibbles per byte, low nibble first, is MLX's eight-nibbles-per-word
/// order); and `weight_scale_2` becomes the f32 `[1]` tensor scale. The
/// caller evaluates the three arrays.
///
/// The result is byte-identical to the host transcode, except that a
/// negative-NaN scale byte (`0xFF`) stays as stored where the decode and
/// re-encode round trip rewrote it to the canonical `0x7F`; both are NaN.
///
/// A block scale the loader already decoded to a float dtype (the Gemma 4
/// selective loader) is not canonical here and keeps the host transcode.
pub(super) fn nvfp4_device_transcode(
    weight: &mlxcel_core::MlxArray,
    scale: &mlxcel_core::MlxArray,
    scale2: &mlxcel_core::MlxArray,
) -> Option<(
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
)> {
    use mlxcel_core::dtype::{FLOAT32, UINT8, UINT32};
    let weight_shape = mlxcel_core::array_shape(weight);
    let [out_dim, packed_dim] = weight_shape[..] else {
        return None;
    };
    // `in_dim = 2 * packed_dim` must be a whole number of 16-element blocks,
    // which also makes `packed_dim` a whole number of u32 words.
    let block_bytes = (NVFP4_SOURCE_GROUP_SIZE / 2) as i32;
    if out_dim <= 0 || packed_dim <= 0 || packed_dim % block_bytes != 0 {
        return None;
    }
    let canonical = mlxcel_core::array_dtype(weight) == UINT8
        && mlxcel_core::array_dtype(scale) == UINT8
        && mlxcel_core::array_shape(scale) == [out_dim, packed_dim / block_bytes]
        && mlxcel_core::array_size(scale2) == 1;
    if !canonical {
        return None;
    }
    let weight_u32 = mlxcel_core::view(&mlxcel_core::contiguous(weight, false), UINT32);
    let global_scale = mlxcel_core::reshape(&mlxcel_core::astype(scale2, FLOAT32), &[1]);
    Some((weight_u32, mlxcel_core::copy(scale), global_scale))
}

/// Wall time of the ModelOpt NVFP4 repack by phase, summed over the layers of
/// one load (issue #3458).
#[derive(Default)]
struct Nvfp4RepackProfile {
    /// Evaluating the packed weight and copying it to a host buffer.
    weight_host_copy: std::time::Duration,
    /// Copying the block scales to host and decoding them to f32.
    scale_decode: std::time::Duration,
    /// Encoding the f32 block scales back to E4M3 bytes.
    scale_reencode: std::time::Duration,
    /// Evaluating the planes of the layers transcoded on the device.
    device_eval: std::time::Duration,
    /// Layers transcoded through host buffers.
    host_transcoded: usize,
    /// Layers transcoded on the device, with no host copy.
    device_transcoded: usize,
}

impl Nvfp4RepackProfile {
    fn report(&self, layers: usize, total: std::time::Duration) {
        tracing::debug!(
            layers,
            host_transcoded = self.host_transcoded,
            device_transcoded = self.device_transcoded,
            total_ms = total.as_millis() as u64,
            weight_host_copy_ms = self.weight_host_copy.as_millis() as u64,
            scale_decode_ms = self.scale_decode.as_millis() as u64,
            scale_reencode_ms = self.scale_reencode.as_millis() as u64,
            device_eval_ms = self.device_eval.as_millis() as u64,
            "ModelOpt NVFP4 repack profile"
        );
    }
}

/// Normalize ModelOpt NVFP4 keys and repack the quantized groups for the
/// running backend. Fails the load when the backend cannot run NVFP4 and a
/// layer cannot be converted (issue #1806); see
/// [`repack_nvfp4_weights_to_quantized`].
pub(crate) fn sanitize_gemma4_nvfp4_weights(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
    materialized: &mut bool,
) -> Result<(), String> {
    // Every Gemma 4 loader comes through here right after reading the
    // checkpoint, so mlx-lm's per-expert tensor scales are resolved against
    // the config on the file's own key names (issue #2351).
    crate::models::switch_layers::apply_native_global_scale_flags(weights, config)?;
    sanitize_modelopt_nvfp4_weights(weights, config)?;
    let expected = config
        .and_then(|c| c.get("text_config").unwrap_or(c).get("num_experts"))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    stack_gemma4_per_expert_planes(weights, expected, materialized)
}

/// Stack a Gemma 4 MoE export's per-expert linears into the
/// `experts.switch_glu.{proj}` planes the model loads.
///
/// mlx-lm stores a layer's experts stacked, as
/// `…layers.{l}.experts.switch_glu.{gate_proj, up_proj, down_proj}`.
/// llm-compressor writes each expert as its own `Linear`,
/// `…layers.{l}.experts.{e}.{gate_proj, up_proj, down_proj}`
/// (`RedHatAI/gemma-4-26B-A4B-it-NVFP4`), and the model then found no
/// `switch_glu` plane. Each expert's NVFP4 tensor scale, which the repack
/// leaves beside its plane, is stacked with it as the per-expert output
/// multiplier ([`crate::models::switch_layers::drain_expert_bank`]).
/// A no-op for a checkpoint without numbered experts.
///
/// Returns `Err` when an expert's plane disagrees in shape or dtype with the
/// others (issue #3297).
///
/// Used by: [`sanitize_gemma4_nvfp4_weights`]
fn stack_gemma4_per_expert_planes(
    weights: &mut mlxcel_core::weights::WeightMap,
    expected: Option<usize>,
    materialized: &mut bool,
) -> Result<(), String> {
    let mut expert_roots: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(".experts.0.gate_proj.weight"))
        .map(|layer| format!("{layer}.experts"))
        .collect();
    expert_roots.sort();

    let keep_input_scale = crate::models::switch_layers::fused_moe_nvfp4_backend()
        != crate::models::switch_layers::FusedMoeNvfp4Backend::None;
    for root in expert_roots {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            if keep_input_scale {
                stack_expert_input_scale_max(
                    weights,
                    &root,
                    proj,
                    &format!("{root}.switch_glu.{proj}"),
                );
            }
            crate::models::switch_layers::drain_expert_bank(
                weights,
                &root,
                proj,
                &format!("{root}.switch_glu.{proj}"),
                materialized,
                expected,
            )?;
        }
    }
    Ok(())
}

/// Normalize ModelOpt NVFP4 keys and repack the `{weight, weight_scale,
/// weight_scale_2}` triplets for the running backend. A compressed-tensors
/// NVFP4 checkpoint's `{weight_packed, weight_scale, weight_global_scale}`
/// linears are first read as such triplets. A no-op for a checkpoint with
/// neither.
///
/// Used by: [`sanitize_gemma4_nvfp4_weights`], [`load_text_weights`] for
/// every other text family whose config declares ModelOpt NVFP4 (issue #2351),
/// and the VLM loaders that read their checkpoint without going through
/// `load_text_weights`: `split_qwen3_5_vlm_weights`, `prepare_qwen2_5_vl_weights`,
/// `prepare_gemma3_vlm_weights` and the Gemma 4 Unified route's
/// `resolve_and_sanitize_gemma4_unified_weights`
pub(crate) fn sanitize_modelopt_nvfp4_weights(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
) -> Result<(), String> {
    compressed_tensors_nvfp4_to_modelopt_triplets(weights, config)?;
    normalize_nvfp4_keys(weights);
    repack_nvfp4_weights_to_quantized(weights, config)?;
    crate::models::modelopt_mixed_precision::repack_mixed_precision_layers(weights, config)?;
    if let Some(mode) = dense_attention_quant_mode() {
        requantize_dense_attention(weights, mode);
    }
    annotate_dense_fp4_execution(weights, config, None)?;
    Ok(())
}

/// Counts emitted by [`annotate_dense_fp4_execution`]. Kept as a value so
/// fixture tests can prove a mixed checkpoint reaches the production loader
/// with the expected per-projection decisions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DenseFp4ExecutionSummary {
    pub weight_only: usize,
    pub dynamic: usize,
    pub static_calibrated: usize,
    pub excluded: usize,
    pub incompatible: usize,
}

impl DenseFp4ExecutionSummary {
    fn total(self) -> usize {
        self.weight_only + self.dynamic + self.static_calibrated + self.excluded + self.incompatible
    }
}

/// The FP4 declarations a load executes under: `config.json`, completed by the
/// checkpoint's separate ModelOpt file when the config carries none.
///
/// Used by: [`annotate_dense_fp4_execution`] and `fp4_inventory`.
pub(crate) fn fp4_execution_metadata(
    config: Option<&Value>,
    model_dir: Option<&Path>,
) -> Result<crate::models::fp4_metadata::Fp4CheckpointMetadata, String> {
    let mut effective = config.cloned().unwrap_or_else(|| serde_json::json!({}));
    if let Some(model_dir) = model_dir
        && let Some(modelopt) = modelopt_quantization_config(config, model_dir)
        && let Some(root) = effective.as_object_mut()
    {
        root.entry("quantization_config".to_string())
            .or_insert(modelopt);
    }
    crate::models::fp4_metadata::Fp4CheckpointMetadata::from_config(Some(&effective))
}

/// Whether `prefix` names a routed expert's projection, numbered or stacked,
/// which routed execution owns rather than the dense path.
///
/// Used by: [`annotate_dense_fp4_execution`] and `fp4_inventory`.
pub(crate) fn is_routed_expert_plane(prefix: &str) -> bool {
    is_numbered_expert_projection(prefix)
        || prefix.contains(".experts.")
        || prefix.contains(".switch_glu.")
        || prefix.contains(".switch_mlp.")
}

/// Attach the normalized dense FP4 contract to every final packed projection.
///
/// The value is a unit f32 scalar because a `WeightMap` stores arrays, while
/// the suffix alone names the disposition and the core loader ignores the
/// payload. Packed weights are never copied or rewritten. MXFP4 expert banks carry the same markers after stacking, without
/// affecting dense counts. Static NVFP4 banks retain their scale guards.
/// Router/score projections are marked excluded: their logits choose discrete
/// experts, so a dense activation-quantization request must not change routing
/// as an accidental side effect.
///
/// Used by: [`sanitize_modelopt_nvfp4_weights`], [`load_text_weights`], and
/// `loading::vlm::finish_vlm_weights_common`, plus the Gemma 4 and Qwen 3.5
/// tensor-parallel loaders after their final namespace transforms.
pub(crate) fn annotate_dense_fp4_execution(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
    model_dir: Option<&Path>,
) -> Result<DenseFp4ExecutionSummary, String> {
    use mlxcel_core::fp4_policy::{Fp4ActivationScheme, Fp4Exclusion, Fp4Format, Fp4Operation};
    use mlxcel_core::layers::{
        DENSE_FP4_DYNAMIC_MARKER, DENSE_FP4_EXCLUDED_MARKER, DENSE_FP4_INCOMPATIBLE_MARKER,
        DENSE_FP4_STATIC_MARKER, DENSE_FP4_WEIGHT_ONLY_MARKER,
    };

    let metadata = fp4_execution_metadata(config, model_dir)?;
    if metadata.is_empty() {
        return Ok(DenseFp4ExecutionSummary::default());
    }

    const MARKERS: [&str; 5] = [
        DENSE_FP4_WEIGHT_ONLY_MARKER,
        DENSE_FP4_DYNAMIC_MARKER,
        DENSE_FP4_STATIC_MARKER,
        DENSE_FP4_EXCLUDED_MARKER,
        DENSE_FP4_INCOMPATIBLE_MARKER,
    ];
    let mut planes = Vec::new();
    for key in weights.keys().filter(|key| key.ends_with(".scales")) {
        let prefix = key.trim_end_matches(".scales");
        let routed = is_routed_expert_plane(prefix);
        let (Some(weight), Some(scales)) =
            (weights.get(&format!("{prefix}.weight")), weights.get(key))
        else {
            continue;
        };
        let Some((mode, _, _)) = mlxcel_model_spec::quant::block_float_layout(
            mlxcel_core::array_dtype(scales) == mlxcel_core::dtype::UINT8,
            &mlxcel_core::array_shape(weight),
            &mlxcel_core::array_shape(scales),
        ) else {
            continue;
        };
        let format = match mode {
            "nvfp4" => Fp4Format::NvFp4,
            "mxfp4" => Fp4Format::MxFp4,
            _ => continue,
        };
        let excluded = if routed {
            let shape = mlxcel_core::array_shape(weight);
            metadata.excludes_bank(prefix, if shape.len() == 3 { shape[0] } else { 0 })
        } else {
            is_moe_routing_score_projection(prefix)
        };
        // Calibrated NVFP4 adapters already validate their scales. Carry
        // explicit refusals across stacking without adding dense metadata.
        if routed && format == Fp4Format::NvFp4 && !excluded {
            continue;
        }
        planes.push((prefix.to_string(), format, excluded, routed));
    }

    let unit = mlxcel_core::from_slice_f32(&[1.0], &[1]);
    let mut summary = DenseFp4ExecutionSummary::default();
    for (prefix, actual_format, excluded, routed) in planes {
        for suffix in MARKERS {
            weights.remove(&format!("{prefix}{suffix}"));
        }
        let operation = if routed {
            Fp4Operation::RoutedMoe
        } else {
            Fp4Operation::Dense
        };
        let projection = metadata.projection(&prefix, operation)?;
        let (suffix, count) = if excluded || projection.exclusion == Fp4Exclusion::Excluded {
            (DENSE_FP4_EXCLUDED_MARKER, &mut summary.excluded)
        } else if !projection.compatible || projection.weight_format != Some(actual_format) {
            (DENSE_FP4_INCOMPATIBLE_MARKER, &mut summary.incompatible)
        } else {
            match projection.activation {
                Fp4ActivationScheme::WeightOnly => {
                    (DENSE_FP4_WEIGHT_ONLY_MARKER, &mut summary.weight_only)
                }
                Fp4ActivationScheme::Dynamic(format) if format == actual_format => {
                    (DENSE_FP4_DYNAMIC_MARKER, &mut summary.dynamic)
                }
                Fp4ActivationScheme::Static(format) if format == actual_format => {
                    (DENSE_FP4_STATIC_MARKER, &mut summary.static_calibrated)
                }
                Fp4ActivationScheme::Dynamic(_) | Fp4ActivationScheme::Static(_) => {
                    (DENSE_FP4_INCOMPATIBLE_MARKER, &mut summary.incompatible)
                }
                _ => (DENSE_FP4_INCOMPATIBLE_MARKER, &mut summary.incompatible),
            }
        };
        if !routed {
            *count += 1;
        }
        weights.insert(format!("{prefix}{suffix}"), mlxcel_core::copy(&unit));
    }
    if summary.total() > 0 {
        tracing::info!(
            target: "mlxcel::fp4",
            weight_only = summary.weight_only,
            dynamic = summary.dynamic,
            static_calibrated = summary.static_calibrated,
            excluded = summary.excluded,
            incompatible = summary.incompatible,
            "normalized dense FP4 execution metadata"
        );
    }
    Ok(summary)
}

/// Whether a packed projection produces MoE routing scores rather than model
/// activations.
///
/// Published families use a terminal `gate`/`gate_1`, a terminal `router`, or
/// `router.proj`; score/scorer spellings cover the same semantic role. Dense
/// MLP activation gates use `gate_proj` and are deliberately not matched.
/// Exact terminal `gate` is conservative for the few non-MoE gating modules:
/// leaving those on W4A16 is safe, while quantizing an unrecognized router can
/// change expert selection before any routed-kernel policy is consulted.
///
/// Used by: [`annotate_dense_fp4_execution`] and `fp4_inventory`.
pub(crate) fn is_moe_routing_score_projection(prefix: &str) -> bool {
    let leaf = prefix.rsplit('.').next().unwrap_or(prefix);
    matches!(
        leaf,
        "gate" | "gate_1" | "router" | "score" | "scores" | "scorer"
    ) || prefix.ends_with(".router.proj")
}

/// Block-float mode `MLXCEL_DENSE_ATTN_QUANT` asks the dense attention
/// projections of a ModelOpt NVFP4 checkpoint to be requantized to at load:
/// `mxfp8` (E4M3 codes, one E8M0 scale per 32 inputs) or `nvfp4` (E2M1 codes,
/// one E4M3 scale per 16 inputs); anything else, or unset, leaves them as the
/// checkpoint stores them. Read once.
///
/// ModelOpt leaves `self_attn` unquantized in exports such as
/// `nvidia/Gemma-4-31B-IT-NVFP4`, so in bf16 those projections are more than
/// half of the bytes a decoded token streams (17 of 31 GB for the 31B model).
/// MXFP8 halves them and NVFP4 quarters them. Both change the numerics, so
/// this is opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseAttnQuant {
    Mxfp8,
    Nvfp4,
}

impl DenseAttnQuant {
    fn params(self) -> (i32, i32, &'static str) {
        match self {
            DenseAttnQuant::Mxfp8 => (32, 8, "mxfp8"),
            DenseAttnQuant::Nvfp4 => (16, 4, "nvfp4"),
        }
    }
}

fn dense_attention_quant_mode() -> Option<DenseAttnQuant> {
    static MODE: std::sync::OnceLock<Option<DenseAttnQuant>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        dense_attention_quant_mode_from(std::env::var("MLXCEL_DENSE_ATTN_QUANT").ok().as_deref())
    })
}

/// Pure parse behind [`dense_attention_quant_mode`].
pub(crate) fn dense_attention_quant_mode_from(value: Option<&str>) -> Option<DenseAttnQuant> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("mxfp8") => Some(DenseAttnQuant::Mxfp8),
        Some("nvfp4") => Some(DenseAttnQuant::Nvfp4),
        _ => None,
    }
}

/// Module prefixes [`requantize_dense_attention`] rewrote, with their mode. A
/// family's per-module quantization lookup consults it, because the packed
/// shapes of an 8-bit group-32 plane also fit a 4-bit group-64 one, and the
/// checkpoint's own defaults would pick the latter.
fn dense_requantized_prefixes()
-> &'static std::sync::Mutex<std::collections::HashMap<String, DenseAttnQuant>> {
    static MAP: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, DenseAttnQuant>>,
    > = std::sync::OnceLock::new();
    MAP.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// The `(group_size, bits)` of a projection requantized at load, looked up
/// with or without the multimodal `language_model.` head; `None` otherwise.
///
/// Used by: Gemma 4's `quant_params_for`
pub(crate) fn dense_requantized_params(prefix: &str) -> Option<(i32, i32)> {
    let map = dense_requantized_prefixes()
        .lock()
        .expect("dense requantization registry poisoned");
    map.get(prefix)
        .or_else(|| {
            prefix
                .strip_prefix("language_model.")
                .and_then(|p| map.get(p))
        })
        .or_else(|| map.get(&format!("language_model.{prefix}")))
        .map(|mode| {
            let (group, bits, _) = mode.params();
            (group, bits)
        })
}

/// Requantize every dense floating-point text `self_attn.{q,k,v,o}_proj`
/// weight in `weights` to `mode`, in place. Projections that
/// are already quantized (they carry `.scales`) and vision-tower weights are
/// left alone. The loader reads the `{weight, scales}` pair at the registered
/// group size and bit width (`dense_requantized_params`).
///
/// Used by: [`sanitize_modelopt_nvfp4_weights`]
fn requantize_dense_attention(weights: &mut mlxcel_core::weights::WeightMap, mode: DenseAttnQuant) {
    let (group, bits, mode_name) = mode.params();
    const SUFFIXES: [&str; 4] = [
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
    ];
    let keys: Vec<String> = weights
        .keys()
        .filter(|k| SUFFIXES.iter().any(|s| k.ends_with(s)) && !k.contains("vision"))
        .cloned()
        .collect();
    let mut converted = 0usize;
    for w_key in keys {
        let prefix = w_key.trim_end_matches(".weight");
        let s_key = format!("{prefix}.scales");
        if weights.contains_key(&s_key) {
            continue;
        }
        let Some(w) = weights.get(&w_key) else {
            continue;
        };
        let dt = mlxcel_core::array_dtype(w);
        let shape = mlxcel_core::array_shape(w);
        let is_float = dt == mlxcel_core::dtype::BFLOAT16
            || dt == mlxcel_core::dtype::FLOAT16
            || dt == mlxcel_core::dtype::FLOAT32;
        if !is_float || shape.len() != 2 || shape[1] % group != 0 {
            continue;
        }
        let q = mlxcel_core::quantize_weights_with_mode(w, group, bits, mode_name);
        let packed = mlxcel_core::quantized_weights_w(&q);
        let scales = mlxcel_core::quantized_weights_scales(&q);
        mlxcel_core::eval(&packed);
        mlxcel_core::eval(&scales);
        dense_requantized_prefixes()
            .lock()
            .expect("dense requantization registry poisoned")
            .insert(prefix.to_string(), mode);
        weights.insert(w_key, packed);
        weights.insert(s_key, scales);
        converted += 1;
    }
    if converted > 0 {
        tracing::info!(
            "MLXCEL_DENSE_ATTN_QUANT: requantized {converted} dense attention projections to {mode_name}"
        );
    }
}

/// The `format` a compressed-tensors (llm-compressor) checkpoint declares for
/// packed NVFP4 weights.
const COMPRESSED_TENSORS_NVFP4_FORMAT: &str = "nvfp4-pack-quantized";

/// Rewrite compressed-tensors NVFP4 linears into ModelOpt's triplet, in place,
/// so the one repack below serves both producers. A no-op for a checkpoint
/// without `weight_packed` + `weight_global_scale` pairs.
///
/// The two layouts hold the same bytes under other names: compressed-tensors'
/// own ModelOpt converter (`entrypoints/convert/converters/modelopt_nvfp4.py`)
/// maps `weight` to `weight_packed` unchanged, keeps `weight_scale`, and
/// writes `weight_global_scale = 1 / weight_scale_2` and
/// `input_global_scale = 1 / input_scale`. This is that mapping backwards:
///
/// * `{p}.weight_packed` becomes `{p}.weight` (two E2M1 codes per byte);
/// * `{p}.weight_scale` stays (one E4M3 scale per 16 elements);
/// * `{p}.weight_global_scale` becomes `{p}.weight_scale_2`, inverted;
/// * a statically calibrated `{p}.input_global_scale` becomes
///   `{p}.input_scale`, inverted. Dynamic and weight-only declarations never
///   manufacture a static sidecar.
///
/// Only a `weight_packed` with a `weight_global_scale` beside it is touched:
/// compressed-tensors' integer `pack-quantized` format also names its plane
/// `weight_packed` but has no global scale. A global scale that is not one
/// finite non-zero number fails the load, since the layer cannot be decoded.
///
/// Used by: [`sanitize_modelopt_nvfp4_weights`]
fn compressed_tensors_nvfp4_to_modelopt_triplets(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: Option<&Value>,
) -> Result<(), String> {
    let mut prefixes: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(".weight_global_scale"))
        .filter(|prefix| weights.contains_key(&format!("{prefix}.weight_packed")))
        .map(str::to_string)
        .collect();
    if prefixes.is_empty() {
        return Ok(());
    }
    prefixes.sort();
    let metadata = crate::models::fp4_metadata::Fp4CheckpointMetadata::from_config(config)?;
    for prefix in &prefixes {
        let weight_key = format!("{prefix}.weight");
        if weights.contains_key(&weight_key) {
            return Err(format!(
                "compressed-tensors NVFP4 layer {prefix} has both weight and weight_packed"
            ));
        }
        let global_key = format!("{prefix}.weight_global_scale");
        let global = weights
            .remove(&global_key)
            .expect("collected from the map above");
        mlxcel_core::eval(&global);
        let value = (mlxcel_core::array_size(&global) == 1).then(|| {
            mlxcel_core::item_f32(&mlxcel_core::astype(&global, mlxcel_core::dtype::FLOAT32))
        });
        let Some(value) = value.filter(|v| v.is_finite() && *v > 0.0) else {
            return Err(format!(
                "compressed-tensors NVFP4 layer {prefix}: weight_global_scale must be one \
                 finite positive number, got {value:?} (shape {:?})",
                mlxcel_core::array_shape(&global)
            ));
        };
        let reciprocal = 1.0 / value;
        if !reciprocal.is_finite() {
            return Err(format!(
                "compressed-tensors NVFP4 layer {prefix}: reciprocal weight_global_scale is not finite for {value:?}"
            ));
        }
        weights.insert(
            format!("{prefix}.weight_scale_2"),
            mlxcel_core::from_slice_f32(&[reciprocal], &[1]),
        );
        let packed = weights
            .remove(&format!("{prefix}.weight_packed"))
            .expect("filtered on this key above");
        weights.insert(weight_key, packed);
        let input_global_key = format!("{prefix}.input_global_scale");
        let input_scale_key = format!("{prefix}.input_scale");
        let projection = metadata.projection(
            prefix,
            if is_numbered_expert_projection(prefix) {
                mlxcel_core::fp4_policy::Fp4Operation::RoutedMoe
            } else {
                mlxcel_core::fp4_policy::Fp4Operation::Dense
            },
        )?;
        let static_nvfp4 = projection.exclusion == mlxcel_core::fp4_policy::Fp4Exclusion::Included
            && projection.activation
                == mlxcel_core::fp4_policy::Fp4ActivationScheme::Static(
                    mlxcel_core::fp4_policy::Fp4Format::NvFp4,
                );
        if static_nvfp4
            && let Some(input_global) = weights.remove(&input_global_key)
            && let Some(value) = checkpoint_scalar(&input_global, &input_global_key, false)?
                .filter(|value| *value > 0.0)
                .map(|value| 1.0 / value)
                .filter(|value| value.is_finite())
        {
            weights.insert(input_scale_key, mlxcel_core::from_slice_f32(&[value], &[1]));
        } else {
            weights.remove(&input_global_key);
            weights.remove(&input_scale_key);
        }
    }
    eprintln!(
        "Read {} compressed-tensors NVFP4 linears as ModelOpt NVFP4 triplets",
        prefixes.len()
    );
    Ok(())
}

/// The ModelOpt-shaped declaration of a compressed-tensors NVFP4 checkpoint,
/// or `None` when `quantization_config` is not one.
///
/// compressed-tensors writes `quant_method: "compressed-tensors"` and `format:
/// "nvfp4-pack-quantized"` with the same `config_groups` shape ModelOpt uses,
/// so the groups are carried over and
/// [`crate::models::gemma4::is_modelopt_nvfp4`] stays the one judge of them
/// (4-bit float weights at group size 16 in every group).
///
/// Used by: [`modelopt_quantization_config`], [`modelopt_nvfp4_group_size`]
fn compressed_tensors_nvfp4_as_modelopt(quantization_config: &Value) -> Option<Value> {
    let text = |key: &str| {
        quantization_config
            .get(key)
            .and_then(Value::as_str)
            .map(|value| value.trim().to_ascii_lowercase())
    };
    if text("quant_method").as_deref() != Some("compressed-tensors")
        || text("format").as_deref() != Some(COMPRESSED_TENSORS_NVFP4_FORMAT)
    {
        return None;
    }
    Some(serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "config_groups": quantization_config.get("config_groups").cloned().unwrap_or(Value::Null),
    }))
}

/// The ModelOpt quantization settings a text checkpoint declares, in the
/// `quantization_config` shape `config.json` carries (`quant_method`,
/// `quant_algo`, `config_groups`), or `None` when it declares none.
///
/// Read from `config.json` (top level or `text_config`) first, and otherwise
/// from the `hf_quant_config.json` ModelOpt writes next to it, which mlx-lm
/// also reads (`{"producer": {"name": "modelopt"}, "quantization":
/// {"quant_algo": "NVFP4", "group_size": 16}}`). The second shape is rewritten
/// into the first so [`crate::models::gemma4::is_modelopt_nvfp4`] stays the one
/// detector, with its `quantized_layers` map carried through when the export is
/// a `MIXED_PRECISION` one. A compressed-tensors `nvfp4-pack-quantized`
/// declaration in `config.json` is rewritten the same way
/// ([`compressed_tensors_nvfp4_as_modelopt`]): it is the same weight format
/// under other tensor names.
fn modelopt_quantization_config(
    config: Option<&Value>,
    model_dir: &std::path::Path,
) -> Option<Value> {
    if let Some(config) = config {
        let null = Value::Null;
        let text_config = config.get("text_config").unwrap_or(&null);
        for root in [config, text_config] {
            let Some(qc) = root.get("quantization_config") else {
                continue;
            };
            if qc
                .get("quant_method")
                .and_then(Value::as_str)
                .is_some_and(|m| {
                    let m = m.trim();
                    m.eq_ignore_ascii_case("modelopt") || m.eq_ignore_ascii_case("modelopt_fp4")
                })
            {
                return Some(qc.clone());
            }
            if let Some(as_modelopt) = compressed_tensors_nvfp4_as_modelopt(qc) {
                return Some(as_modelopt);
            }
        }
    }
    let raw = mlxcel_core::weights::read_regular_file_bounded(
        &model_dir.join("hf_quant_config.json"),
        mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
    )
    .ok()?;
    let file: Value = serde_json::from_str(&raw).ok()?;
    let producer = file.pointer("/producer/name").and_then(Value::as_str);
    if !producer.is_some_and(|p| p.trim().eq_ignore_ascii_case("modelopt")) {
        return None;
    }
    let settings = file.get("quantization")?;
    let group_size = settings
        .get("group_size")
        .and_then(Value::as_i64)
        .unwrap_or(16);
    let mut declaration = serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": settings.get("quant_algo").cloned().unwrap_or(Value::Null),
        "config_groups": {
            "group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": group_size}}
        },
    });
    // ModelOpt writes the per-layer formats of a `MIXED_PRECISION` export only
    // here. Carry the map through so the mixed-precision detector and the
    // FP8/MXFP8 pre-pass see the same declaration the file does; without it, a
    // mixed checkpoint reads as a plain NVFP4 one and repacks nothing.
    if let Some(layers) = settings.get("quantized_layers") {
        declaration["quantized_layers"] = layers.clone();
    }
    Some(declaration)
}

/// Whether a non-Gemma text checkpoint is a ModelOpt NVFP4 export, or a
/// compressed-tensors NVFP4 one, whose triplets its loader must repack (issue
/// #2351).
///
/// Used by: [`load_text_weights`], the Qwen3.5 VLM loader's
/// `split_qwen3_5_vlm_weights`, and Ricursive's loader, which refuses the
/// export by name
pub(crate) fn is_modelopt_nvfp4_text_checkpoint(
    config: Option<&Value>,
    model_dir: &std::path::Path,
) -> bool {
    modelopt_quantization_config(config, model_dir)
        .is_some_and(|qc| crate::models::gemma4::is_modelopt_nvfp4(&qc))
}

/// The group size a family loads a ModelOpt NVFP4 checkpoint's layers with,
/// for a family whose config reader only knows MLX's `quantization` block.
///
/// The direct transcode keeps ModelOpt's 16-element NVFP4 blocks, so a family
/// that would otherwise fall back to its affine default of 64 loads every
/// repacked linear with the wrong group size. `None` unless
/// `quantization_config` declares ModelOpt NVFP4.
///
/// Used by: the `group_size()` accessors of PhiMoE, Mistral 4, Qwen3 and
/// Qwen3-MoE and Llama/Qwen2.5
pub(crate) fn modelopt_nvfp4_group_size(quantization_config: Option<&Value>) -> Option<i32> {
    let qc = quantization_config?;
    let declared = crate::models::gemma4::is_modelopt_nvfp4(qc)
        || compressed_tensors_nvfp4_as_modelopt(qc)
            .is_some_and(|as_modelopt| crate::models::gemma4::is_modelopt_nvfp4(&as_modelopt));
    declared.then_some(NVFP4_SOURCE_GROUP_SIZE as i32)
}

/// Give a text config the layout of an NVFP4 export's repacked linears, for a
/// family whose config reader only knows MLX's `quantization` block.
///
/// An export from NVIDIA ModelOpt or compressed-tensors (llm-compressor)
/// declares its format in `quantization_config` (or ModelOpt's
/// `hf_quant_config.json`) and has no `quantization` block, so the family
/// falls back to its affine default of 64 / 4 and every repacked linear is
/// loaded from its tensor shapes with a `quantized layout does not match
/// declared metadata` warning. This inserts `{"group_size": 16, "bits": 4}`,
/// the layout the direct transcode keeps. Returns whether it did; a config
/// that already has a `quantization` block, or a checkpoint that declares no
/// NVFP4, is left alone.
///
/// `model_dir` is where `hf_quant_config.json` would be; `None` for a caller
/// that only has the parsed config, which then reads `quantization_config`
/// alone.
///
/// Used by: the Qwen3.5 text loader (`Qwen35Model::load`), the Qwen3.5 VLM
/// loader (`load_qwen3_5_vlm_with_variant`) and `qwen35_text_config`
/// (`src/loading/special.rs`)
pub(crate) fn merge_modelopt_nvfp4_quantization(
    text_config: &mut Value,
    full_config: &Value,
    model_dir: Option<&std::path::Path>,
) -> Result<bool, String> {
    if text_config.get("quantization").is_some() {
        return Ok(false);
    }
    let declared = match model_dir {
        Some(model_dir) => is_modelopt_nvfp4_text_checkpoint(Some(full_config), model_dir),
        None => [Some(full_config), full_config.get("text_config")]
            .into_iter()
            .flatten()
            .any(|root| modelopt_nvfp4_group_size(root.get("quantization_config")).is_some()),
    };
    if !declared {
        return Ok(false);
    }
    let object = text_config.as_object_mut().ok_or_else(|| {
        "Cannot merge the NVFP4 quantization block into a non-object config".to_string()
    })?;
    object.insert(
        "quantization".to_string(),
        serde_json::json!({ "group_size": NVFP4_SOURCE_GROUP_SIZE, "bits": 4 }),
    );
    Ok(true)
}

/// Drop k_proj / v_proj / k_norm weight entries that belong to KV-shared
/// layers so they are never materialized into MLX arrays.
///
/// Gemma 4 models have a suffix of `num_kv_shared_layers` layers that reuse
/// the key/value projections from earlier non-shared layers.  The safetensors
/// checkpoints may still contain those weight tensors (they are simply
/// ignored at runtime), which needlessly inflate VRAM usage.
///
/// Upstream mlx-lm applied the same strip inside `Model.sanitize()` in
/// PR #1240 (commit df1d3f3).
///
/// The `config` value is the parsed top-level `config.json`.  Both the
/// text-only format (fields directly at the top level) and the VLM format
/// (`text_config` sub-object) are handled.
///
/// Used by: load_text_weights, load_gemma4_vlm (vlm_gemma.rs)
pub(crate) fn strip_gemma4_kv_shared_weights(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: &Value,
) {
    // Resolve the text_config sub-object when present (VLM layout), otherwise
    // fall back to the top-level object (text-only layout).
    let text_cfg = config.get("text_config").unwrap_or(config);

    let num_hidden_layers = match text_cfg.get("num_hidden_layers").and_then(Value::as_u64) {
        Some(n) => n as usize,
        None => return, // Cannot determine layer count; skip stripping.
    };
    let num_kv_shared_layers = text_cfg
        .get("num_kv_shared_layers")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    if num_kv_shared_layers == 0 {
        return;
    }

    let first_kv_shared = mlxcel_model_spec::kv_sharing::first_kv_shared_layer(
        num_hidden_layers,
        num_kv_shared_layers,
    );

    // Suffixes that must not exist for language-model KV-shared layers.
    const KV_PROJ_SUFFIXES: &[&str] = &[
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.k_norm",
    ];

    // Language-model layer key prefixes.  Keys belonging to vision_tower,
    // audio_tower, or other sub-modules also contain "layers." and potentially
    // share the same layer indices, so we must anchor the search to the
    // language model namespace.
    const LM_LAYER_PREFIXES: &[&str] = &["language_model.model.layers.", "model.layers."];

    // Collect keys to remove up-front to satisfy the borrow checker.
    let to_remove: Vec<String> = weights
        .keys()
        .filter(|k| {
            // Only consider keys that live inside a language-model layer
            // namespace to avoid accidentally stripping vision/audio encoder
            // weights whose layer indices happen to overlap.
            let layer_offset = LM_LAYER_PREFIXES
                .iter()
                .find_map(|prefix| k.strip_prefix(*prefix).map(|rest| (rest, *prefix)));
            if let Some((after_prefix, _)) = layer_offset {
                let idx_str = after_prefix.split('.').next().unwrap_or("");
                if let Ok(layer_idx) = idx_str.parse::<usize>()
                    && layer_idx >= first_kv_shared
                {
                    return KV_PROJ_SUFFIXES.iter().any(|suffix| k.contains(suffix));
                }
            }
            false
        })
        .cloned()
        .collect();

    if !to_remove.is_empty() {
        tracing::debug!(
            count = to_remove.len(),
            first_kv_shared,
            "stripping k_proj/v_proj/k_norm weights for KV-shared layers"
        );
        for key in to_remove {
            weights.remove(&key);
        }
    }
}

fn tensor_view_to_array(
    name: &str,
    tensor: &TensorView<'_>,
    mode: SelectiveLoadMode,
    mut owned_buffers: Option<&mut Vec<Vec<u8>>>,
) -> Result<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>, String> {
    let shape: Vec<i32> = tensor
        .shape()
        .iter()
        .map(|&dim| {
            i32::try_from(dim)
                .map_err(|_| format!("Tensor {name} has dimension {dim} that exceeds i32"))
        })
        .collect::<Result<_, _>>()?;

    let array = match tensor.dtype() {
        SafeTensorDtype::BF16 => {
            if mode == SelectiveLoadMode::Borrowed {
                let owned_buffers = owned_buffers.as_mut().ok_or_else(|| {
                    format!("Missing owned buffer storage for borrowed tensor {name}")
                })?;
                let mut buffer = Vec::with_capacity(tensor.data().len() * 2);
                for chunk in tensor.data().chunks_exact(std::mem::size_of::<u16>()) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                    let value = f32::from_bits(bits << 16);
                    buffer.extend_from_slice(&value.to_le_bytes());
                }
                owned_buffers.push(buffer);
                let backing = owned_buffers
                    .last()
                    .ok_or_else(|| format!("Failed to retain borrowed buffer for tensor {name}"))?;
                mlxcel_core::from_bytes_nocopy(backing, &shape, mlxcel_core::dtype::FLOAT32)
            } else if mode == SelectiveLoadMode::DeferredMaterialize {
                // Gemma 4 quantized checkpoints store scales, biases, norm
                // weights, and layer scalars as bf16. Preserve them as native
                // bf16 leaves so decode graphs do not inherit a
                // from_f32 -> astype(bf16/f16) loader subgraph for every
                // tensor use.
                mlxcel_core::from_bytes_f16(tensor.data(), &shape, true)
            } else if should_convert_bf16_to_f16() {
                // Deliberately NOT `bf16_to_f16_at_load`, even though this is a
                // load-time dtype choice. This function has no `config`, so it
                // cannot honor the f16-fragile family exception, and calling the
                // shared policy from here would convert an Apertus or BitNet
                // checkpoint on pre-Ampere that the policy means to leave alone.
                //
                // The Apple Silicon predicate is safe here because it depends on
                // nothing but the host. On CUDA this arm leaves a bf16 leaf and
                // `convert_bf16_weights` applies the real policy a moment later,
                // with the config in hand. That costs one extra pass over the
                // bf16 tensors and is the correct trade.
                let values = tensor
                    .data()
                    .chunks_exact(std::mem::size_of::<u16>())
                    .map(|chunk| {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                        f32::from_bits(bits << 16)
                    })
                    .collect::<Vec<_>>();
                let array = mlxcel_core::from_slice_f32(&values, &shape);
                mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16)
            } else {
                let values = tensor
                    .data()
                    .chunks_exact(std::mem::size_of::<u16>())
                    .map(|chunk| {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                        f32::from_bits(bits << 16)
                    })
                    .collect::<Vec<_>>();
                let array = mlxcel_core::from_slice_f32(&values, &shape);
                mlxcel_core::astype(&array, mlxcel_core::dtype::BFLOAT16)
            }
        }
        SafeTensorDtype::F16 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::FLOAT16)
            } else {
                mlxcel_core::from_bytes_f16(tensor.data(), &shape, false)
            }
        }
        SafeTensorDtype::F32 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::FLOAT32)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::FLOAT32)
            }
        }
        SafeTensorDtype::U32 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::UINT32)
            } else {
                let bytes = tensor.data();
                let words: Vec<u32>;
                let slice = {
                    let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u32>() };
                    if prefix.is_empty() && suffix.is_empty() {
                        aligned
                    } else {
                        words = bytes
                            .chunks_exact(std::mem::size_of::<u32>())
                            .map(|chunk| {
                                u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                            })
                            .collect();
                        words.as_slice()
                    }
                };
                mlxcel_core::from_slice_u32(slice, &shape)
            }
        }
        SafeTensorDtype::U64 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::UINT64)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::UINT64)
            }
        }
        SafeTensorDtype::I32 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::INT32)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::INT32)
            }
        }
        SafeTensorDtype::I64 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::INT64)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::INT64)
            }
        }
        SafeTensorDtype::U8 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::UINT8)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::UINT8)
            }
        }
        SafeTensorDtype::I8 => {
            if mode == SelectiveLoadMode::Borrowed {
                mlxcel_core::from_bytes_nocopy(tensor.data(), &shape, mlxcel_core::dtype::INT8)
            } else {
                mlxcel_core::from_bytes(tensor.data(), &shape, mlxcel_core::dtype::INT8)
            }
        }
        SafeTensorDtype::F8_E4M3 => {
            // MLX has no native float8 dtype; convert F8_E4M3 → f16 at load time.
            // Used by nvfp4 Gemma 4 checkpoints (weight_scale tensors).
            if mode == SelectiveLoadMode::Borrowed {
                let owned_buffers = owned_buffers.as_mut().ok_or_else(|| {
                    format!("Missing owned buffer storage for borrowed F8_E4M3 tensor {name}")
                })?;
                let values: Vec<f32> = tensor.data().iter().map(|&b| f8_e4m3_to_f32(b)).collect();
                let mut buffer = Vec::with_capacity(values.len() * 4);
                for v in &values {
                    buffer.extend_from_slice(&v.to_le_bytes());
                }
                owned_buffers.push(buffer);
                let backing = owned_buffers
                    .last()
                    .ok_or_else(|| format!("Failed to retain buffer for F8_E4M3 tensor {name}"))?;
                let array =
                    mlxcel_core::from_bytes_nocopy(backing, &shape, mlxcel_core::dtype::FLOAT32);
                mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16)
            } else {
                let values: Vec<f32> = tensor.data().iter().map(|&b| f8_e4m3_to_f32(b)).collect();
                let array = mlxcel_core::from_slice_f32(&values, &shape);
                mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16)
            }
        }
        SafeTensorDtype::F8_E5M2 => {
            // MLX has no native float8 dtype; convert F8_E5M2 → f16 at load time.
            if mode == SelectiveLoadMode::Borrowed {
                let owned_buffers = owned_buffers.as_mut().ok_or_else(|| {
                    format!("Missing owned buffer storage for borrowed F8_E5M2 tensor {name}")
                })?;
                let values: Vec<f32> = tensor.data().iter().map(|&b| f8_e5m2_to_f32(b)).collect();
                let mut buffer = Vec::with_capacity(values.len() * 4);
                for v in &values {
                    buffer.extend_from_slice(&v.to_le_bytes());
                }
                owned_buffers.push(buffer);
                let backing = owned_buffers
                    .last()
                    .ok_or_else(|| format!("Failed to retain buffer for F8_E5M2 tensor {name}"))?;
                let array =
                    mlxcel_core::from_bytes_nocopy(backing, &shape, mlxcel_core::dtype::FLOAT32);
                mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16)
            } else {
                let values: Vec<f32> = tensor.data().iter().map(|&b| f8_e5m2_to_f32(b)).collect();
                let array = mlxcel_core::from_slice_f32(&values, &shape);
                mlxcel_core::astype(&array, mlxcel_core::dtype::FLOAT16)
            }
        }
        dtype => {
            return Err(format!(
                "Unsupported safetensors dtype {dtype:?} for selectively loaded tensor {name}"
            ));
        }
    };

    if mode == SelectiveLoadMode::Materialize {
        // from_bytes() borrows the source mmap until evaluation, so
        // materialized selective loads must force realization before the
        // shard mapping is dropped.
        mlxcel_core::eval(&array);
    }
    Ok(array)
}

fn load_filtered_shard<F>(
    path: &Path,
    weights: &mut mlxcel_core::weights::WeightMap,
    keep: F,
    prefer_native_full_shard_load: bool,
    mode: SelectiveLoadMode,
    backing_mmaps: Option<&mut Vec<memmap2::Mmap>>,
    mut owned_buffers: Option<&mut Vec<Vec<u8>>>,
) -> Result<(), String>
where
    F: Fn(&str) -> bool + Copy,
{
    let debug_gemma4 = std::env::var_os("MLXCEL_DEBUG_GEMMA4_LOAD").is_some();
    let file = File::open(path)
        .map_err(|e| format!("Failed to open safetensors shard {}: {e}", path.display()))?;
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .map_err(|e| format!("Failed to mmap safetensors shard {}: {e}", path.display()))?;
    let tensors = SafeTensors::deserialize(&mmap)
        .map_err(|e| format!("Failed to parse safetensors shard {}: {e}", path.display()))?;

    let selected_names: Vec<String> = tensors
        .names()
        .into_iter()
        .filter(|name| keep(name))
        .map(str::to_string)
        .collect();

    if selected_names.is_empty() {
        return Ok(());
    }

    if mode == SelectiveLoadMode::Materialize
        && prefer_native_full_shard_load
        && selected_names.len() == tensors.len()
    {
        drop(tensors);
        drop(mmap);
        weights.extend(mlxcel_core::weights::load_safetensors(path)?);
        return Ok(());
    }

    if debug_gemma4 {
        eprintln!(
            "gemma4 selective shard {} (selected {} / total {})",
            path.display(),
            selected_names.len(),
            tensors.len()
        );
    }

    for name in selected_names {
        let tensor = tensors
            .tensor(&name)
            .map_err(|e| format!("Failed to read tensor {name} from {}: {e}", path.display()))?;
        if debug_gemma4 {
            eprintln!("  loading {name} {:?} {:?}", tensor.dtype(), tensor.shape());
        }
        let array = tensor_view_to_array(&name, &tensor, mode, owned_buffers.as_deref_mut())?;
        if debug_gemma4 {
            eprintln!(
                "  loaded {name} mlx_dtype={}",
                mlxcel_core::array_dtype(&array)
            );
        }
        weights.insert(name, array);
    }

    drop(tensors);
    if let Some(backing_mmaps) = backing_mmaps {
        backing_mmaps.push(mmap);
    }

    Ok(())
}

/// Load a selected subset of checkpoint tensors through the safetensors parser.
///
/// Unlike MLX's native whole-shard loader, this path parses the shard table
/// first and materializes only names accepted by `keep`. It is therefore the
/// canonical boundary for host-only sub-stacks paired with an independent
/// backend: unrelated quantized tensors in the same shard cannot make the host
/// reference fail before filtering is applied.
pub(crate) fn load_weights_from_dir_with_filter<P, F>(
    model_dir: P,
    keep: F,
    prefer_native_full_shard_load: bool,
) -> Result<mlxcel_core::weights::WeightMap, String>
where
    P: AsRef<Path>,
    F: Fn(&str) -> bool + Copy,
{
    let model_dir = model_dir.as_ref();
    let mut weights = mlxcel_core::weights::WeightMap::new();

    let mut shard_paths: Vec<_> = std::fs::read_dir(model_dir)
        .map_err(|e| format!("Failed to read directory: {e}"))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    shard_paths.sort();

    for path in shard_paths {
        load_filtered_shard(
            &path,
            &mut weights,
            keep,
            prefer_native_full_shard_load,
            SelectiveLoadMode::Materialize,
            None,
            None,
        )?;
    }

    Ok(weights)
}

fn load_gemma4_text_weights<P: AsRef<Path>>(
    model_dir: P,
) -> Result<mlxcel_core::weights::WeightMap, String> {
    // MLX's native load_safetensors currently crashes on Gemma 4 shards,
    // including pure language-model shards. Keep Gemma 4 on the selective
    // mmap + eager materialization path until the native loader can handle
    // these checkpoints.
    let mut weights = load_weights_from_dir_with_filter(model_dir, is_gemma4_text_weight, false)?;
    adopt_gemma4_language_model_prefix(&mut weights);
    Ok(weights)
}

pub(crate) fn load_gemma4_text_weights_with_backing<P: AsRef<Path>>(
    model_dir: P,
) -> Result<(mlxcel_core::weights::WeightMap, Gemma4WeightBacking), String> {
    // This used to carry its own copy of the family loader's body, differing
    // only in the `keep` filter. The copies then drifted, and the drift was not
    // theoretical: the load-time dtype policy was added to this one while the
    // VLM and unified variants, which delegate, went without it. Diagnosing
    // that cost three wrong guesses about where Gemma 4 loads, because both
    // functions look right when read on their own.
    let (mut weights, backing) =
        load_gemma4_family_weights_with_backing(model_dir, is_gemma4_text_weight)?;
    adopt_gemma4_language_model_prefix(&mut weights);
    Ok((weights, backing))
}

pub(crate) fn load_gemma4_vlm_weights_with_backing<P: AsRef<Path>>(
    model_dir: P,
) -> Result<(mlxcel_core::weights::WeightMap, Gemma4WeightBacking), String> {
    load_gemma4_family_weights_with_backing(model_dir, is_gemma4_vlm_weight)
}

/// Load `gemma4_unified` checkpoint weights (text backbone + encoder-free
/// `vision_embedder.*` + `embed_vision.*` / `embed_audio.*`) with backing.
pub(crate) fn load_gemma4_unified_weights_with_backing<P: AsRef<Path>>(
    model_dir: P,
) -> Result<(mlxcel_core::weights::WeightMap, Gemma4WeightBacking), String> {
    load_gemma4_family_weights_with_backing(model_dir, is_gemma4_unified_weight)
}

/// Trailing suffixes of the Gemma 4 vision clipped-linear calibration
/// tensors. These exist only when `vision_config.use_clipped_linears` is
/// true; otherwise they are dropped at load time (mirroring the mlx-vlm
/// `DiffusionGemma` sanitize, which never materializes them for the
/// unclipped tower the chat checkpoint ships).
const VISION_CLIP_CALIBRATION_SUFFIXES: [&str; 4] =
    [".input_max", ".input_min", ".output_max", ".output_min"];

/// Whether a checkpoint key belongs to the DiffusionGemma text backbone
/// (issue #217, phase 1): the decoder (`model.decoder.*`: embed, layers,
/// norm, self_conditioning) and the encoder's per-layer scalars
/// (`model.encoder.language_model.*`).
fn is_diffusion_gemma_text_weight(name: &str) -> bool {
    name.starts_with("model.decoder.") || name.starts_with("model.encoder.language_model.")
}

/// Whether a checkpoint key belongs to the DiffusionGemma vision front-end
/// (issue #217, phase 2): the vision tower (`model.encoder.vision_tower.*`)
/// and the multimodal embedder (`model.encoder.embed_vision.*`).
fn is_diffusion_gemma_vision_weight(name: &str) -> bool {
    name.starts_with("model.encoder.vision_tower.")
        || name.starts_with("model.encoder.embed_vision.")
}

/// Weight filter for the full DiffusionGemma checkpoint.
///
/// Keeps the text backbone unconditionally and the vision front-end when
/// present. When `use_clipped_linears` is false, the unused clipped-linear
/// calibration tensors (`*.input_max` / `*.input_min` / `*.output_max` /
/// `*.output_min`) are dropped from the vision tower, matching the upstream
/// sanitize. Text-only checkpoints simply carry no vision keys, so vision
/// loading is skipped downstream.
pub(crate) fn keep_diffusion_gemma_weight(name: &str, use_clipped_linears: bool) -> bool {
    if is_diffusion_gemma_text_weight(name) {
        return true;
    }
    if is_diffusion_gemma_vision_weight(name) {
        if !use_clipped_linears
            && VISION_CLIP_CALIBRATION_SUFFIXES
                .iter()
                .any(|suffix| name.ends_with(suffix))
        {
            return false;
        }
        return true;
    }
    false
}

/// Load the DiffusionGemma weights (text backbone plus the vision front-end
/// when present) with retained mmap backing.
///
/// `use_clipped_linears` mirrors `vision_config.use_clipped_linears`: when
/// false the vision tower's clipped-linear calibration tensors are dropped.
pub(crate) fn load_diffusion_gemma_weights_with_backing<P: AsRef<Path>>(
    model_dir: P,
    use_clipped_linears: bool,
) -> Result<(mlxcel_core::weights::WeightMap, Gemma4WeightBacking), String> {
    load_gemma4_family_weights_with_backing(model_dir, move |name| {
        keep_diffusion_gemma_weight(name, use_clipped_linears)
    })
}

/// Shared Gemma 4 family weight loader with a caller-supplied prefix filter.
fn load_gemma4_family_weights_with_backing<P: AsRef<Path>, F>(
    model_dir: P,
    keep: F,
) -> Result<(mlxcel_core::weights::WeightMap, Gemma4WeightBacking), String>
where
    F: Fn(&str) -> bool + Copy,
{
    let model_dir = model_dir.as_ref();
    let mut weights = mlxcel_core::weights::WeightMap::new();
    let mut backing = Gemma4WeightBacking::default();

    let mut shard_paths: Vec<_> = std::fs::read_dir(model_dir)
        .map_err(|e| format!("Failed to read directory: {e}"))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    shard_paths.sort();

    for path in shard_paths {
        load_filtered_shard(
            &path,
            &mut weights,
            keep,
            false,
            SelectiveLoadMode::DeferredMaterialize,
            Some(&mut backing.mmaps),
            Some(&mut backing.owned_buffers),
        )?;
    }

    // The Gemma 4 family reaches none of the call sites that own the load-time
    // dtype policy: `models::gemma4`, `loading::vlm_gemma`,
    // `loading::vlm_gemma_unified`, and the tensor-parallel runtime all arrive
    // here instead of at `load_text_weights` or `finish_vlm_weights_common`,
    // because MLX's native `load_safetensors` crashes on these shards and the
    // family needs the selective loader above. So the policy is applied here,
    // in the one function every Gemma 4 variant shares.
    //
    // Without it the family keeps bf16 unconditionally on every backend, and on
    // pre-Ampere CUDA that means paying the full emulation penalty with no way
    // to opt out: `MLXCEL_CUDA_F16_NORMALIZE` in either direction changes
    // nothing, because nothing on this path reads it. That was measured, not
    // inferred. Forcing conversion past the f16-fragile list left the
    // perplexity of `gemma-4-26b-a4b-it-4bit` bit-identical across all three
    // arms, which is what a policy nobody consults looks like from outside, and
    // is easy to misread as the fragile exclusion doing its job.
    //
    // Conversion runs before the eval so the f16 arrays are what gets evaluated
    // and detached, rather than evaluating bf16 leaves and then replacing them.
    let parsed_config = std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .map(|config_str| sanitize_config_json(&config_str))
        .and_then(|config_str| serde_json::from_str::<Value>(&config_str).ok());
    let is_quantized = parsed_config
        .as_ref()
        .is_some_and(config_has_quantization_metadata);
    if bf16_to_f16_at_load(is_quantized, parsed_config.as_ref())
        && convert_bf16_weights(&mut weights)
    {
        warn_bf16_precision();
    }

    let ptrs: Vec<*const mlxcel_core::MlxArray> = weights
        .values()
        .filter_map(|v| v.as_ref().map(|arr| arr as *const mlxcel_core::MlxArray))
        .collect();
    if !ptrs.is_empty() {
        unsafe { mlxcel_core::eval_all(&ptrs) };
        unsafe { mlxcel_core::detach_all(&ptrs) };
    }

    Ok((weights, backing))
}

/// Copy `keys` from a wrapper config into its nested text config where the
/// nested one lacks them (or holds `null`). A value the text config sets wins.
///
/// Used by: the Mistral 3 wrapper loaders, text-only and VLM
pub(crate) fn inherit_config_keys_if_missing(
    text_config: &mut Value,
    wrapper: &Value,
    keys: &[&str],
) -> Result<(), String> {
    let text_config = text_config
        .as_object_mut()
        .ok_or("Expected text_config to be a JSON object")?;
    for key in keys {
        if text_config.get(*key).is_none_or(Value::is_null)
            && let Some(value) = wrapper.get(*key).filter(|value| !value.is_null())
        {
            text_config.insert((*key).to_string(), value.clone());
        }
    }
    Ok(())
}

/// Ensure lm_head weights exist for models with tied embeddings.
///
/// Many models share embedding weights for the output projection (lm_head).
/// When tie_word_embeddings is true (or omitted), lm_head.weight may not be
/// saved in safetensors. This function auto-detects the missing weight and
/// copies model.embed_tokens.* → lm_head.* so model loaders work uniformly.
///
/// Auto-detection: if tie_word_embeddings is explicitly false, do nothing.
/// Otherwise (true or absent), copy if lm_head.weight is missing.
///
/// Used by: all VLM loaders, load_model_from_weights, load_text_weights
pub fn sanitize_tied_embeddings(
    weights: &mut mlxcel_core::weights::WeightMap,
    config: &serde_json::Value,
) {
    let tie = config
        .get("tie_word_embeddings")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("tie_word_embeddings"))
        })
        .and_then(|v| v.as_bool());

    if tie == Some(false) {
        return;
    }

    if !weights.contains_key("lm_head.weight") {
        for suffix in &[
            "weight",
            "scales",
            "biases",
            mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_DYNAMIC_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_STATIC_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_INCOMPATIBLE_MARKER.trim_start_matches('.'),
        ] {
            let src = format!("model.embed_tokens.{}", suffix);
            let dst = format!("lm_head.{}", suffix);
            if let Some(w) = weights.get(&src) {
                weights.insert(dst, mlxcel_core::copy(w));
            }
        }
    }

    if !weights.contains_key("language_model.lm_head.weight") {
        for suffix in &[
            "weight",
            "scales",
            "biases",
            mlxcel_core::layers::DENSE_FP4_WEIGHT_ONLY_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_DYNAMIC_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_STATIC_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_EXCLUDED_MARKER.trim_start_matches('.'),
            mlxcel_core::layers::DENSE_FP4_INCOMPATIBLE_MARKER.trim_start_matches('.'),
        ] {
            let src = format!("language_model.model.embed_tokens.{}", suffix);
            let dst = format!("language_model.lm_head.{}", suffix);
            if let Some(w) = weights.get(&src) {
                weights.insert(dst, mlxcel_core::copy(w));
            }
        }
    }
}

/// Load weights from a model directory with automatic tied-embedding sanitization.
///
/// Convenience wrapper around [`load_text_weights`] for the common case
/// where no [`mlxcel_core::weights::WeightTransform`] hook is needed.
/// Equivalent to `load_text_weights(model_dir, None)`.
///
/// Kept for source compatibility with older call sites and tests that
/// expected the original entry point. New call sites should call
/// [`load_text_weights`] directly so the optional transform hook stays
/// visible at the call site.
///
/// Used by: legacy text-model load() shims, fixture-based sanitize tests
pub fn load_and_sanitize_weights<P: AsRef<std::path::Path>>(
    model_dir: P,
) -> Result<mlxcel_core::weights::WeightMap, String> {
    load_text_weights(model_dir, None)
}

/// Consolidated text model weight load entry point.
///
/// This is the single funnel through which every text model load path
/// (and the distributed pipeline / tensor-parallel runtimes) reads
/// safetensors, parses `config.json`, ensures `lm_head` weights exist,
/// and applies Apple Silicon precision policy.
///
/// On Apple Silicon, bf16 tensors are automatically converted to f16 for
/// performance.  No Apple GPU (M1–M5) has native bf16 ALU hardware — bf16
/// arithmetic is emulated via f32 upcast/truncate, yielding f32 throughput.
/// f16 is strictly better: on M3/M4 it unlocks ~2x compute throughput via
/// fp16 co-issue, and on M1/M2 there is no penalty.  Non-Apple backends
/// keep bf16 as-is since they may support it natively.
///
/// The optional `transform` parameter is the Axis A "weight-load
/// surgery" hook. It is invoked *after* basic
/// sanitization (tied embeddings, NVFP4 repack, KV-shared stripping)
/// and *before* the Apple Silicon bf16 → f16 conversion, so any
/// transform observes weights in the same layout the model graph would
/// see them. When `transform` is `None` the call is bit-exact identical
/// to the pre-refactor `load_and_sanitize_weights` path.
///
/// ## Active-pipeline fallback
///
/// When the explicit `transform` parameter is `None` *and* the
/// `surgery` feature is enabled *and* the CLI has installed an active
/// pipeline via `crate::surgery::set_active_pipeline(...)`, this
/// function transparently uses that pipeline as the transform. This is
/// the integration glue that lets `mlxcel generate --surgery foo.yaml`
/// thread surgery through the 60+ model-family loaders without
/// modifying each loader's `load_text_weights(_, None)` call site.
///
/// When no `--surgery` flag is provided the active-pipeline slot is
/// `None`, the snapshot fast-path returns `None` (a single relaxed
/// `OnceLock::get` load), and the load path is byte-for-byte identical
/// to the earlier baseline. The same is true at compile time on
/// builds with `--no-default-features` (no `surgery` feature → the
/// active-pipeline lookup is compiled out entirely).
///
/// Used by: text model `load()` (all 60+ entry points in src/models/),
/// stage_executor pipeline (deepseek_v3, deepseek_v32, glm4, glm_moe_dsa,
/// llama (also the qwen2 stage), llama4, mistral, mixtral, qwen3,
/// qwen3_moe), tensor_parallel llama_runtime
pub fn load_text_weights<P: AsRef<std::path::Path>>(
    model_dir: P,
    transform: Option<&dyn mlxcel_core::weights::WeightTransform>,
) -> Result<mlxcel_core::weights::WeightMap, String> {
    super::switch_layers::with_owned_stack_cache(
        |m| load_text_weights_tracked(model_dir, transform, m, None),
        std::convert::identity,
    )
}

pub(super) fn load_text_weights_tracked<P: AsRef<std::path::Path>>(
    model_dir: P,
    transform: Option<&dyn mlxcel_core::weights::WeightTransform>,
    materialized: &mut bool,
    stage: Option<&crate::distributed::pipeline::LayerFilter>,
) -> Result<mlxcel_core::weights::WeightMap, String> {
    let model_dir = model_dir.as_ref();
    let config_path = model_dir.join("config.json");
    let parsed_config = std::fs::read_to_string(&config_path)
        .ok()
        .map(|config_str| sanitize_config_json(&config_str))
        .and_then(|config_str| serde_json::from_str::<Value>(&config_str).ok());

    let is_gemma4 = parsed_config.as_ref().is_some_and(is_gemma4_model_config);
    // Gemma 4 repacks its ModelOpt triplets through its own sanitizer below;
    // every other text family takes the same repack here (issue #2351).
    // Laguna stacks its compressed-tensors NVFP4 expert planes in its own
    // sanitizer (`laguna_sanitize`, issue #1347), which reads them under their
    // `weight_packed` names, so the shared repack must not rename them first.
    let laguna_compressed_tensors = parsed_config.as_ref().is_some_and(|config| {
        config.get("model_type").and_then(Value::as_str) == Some("laguna")
            && config
                .get("quantization_config")
                .is_some_and(|qc| compressed_tensors_nvfp4_as_modelopt(qc).is_some())
    });
    let is_modelopt_nvfp4 = !is_gemma4
        && !laguna_compressed_tensors
        && is_modelopt_nvfp4_text_checkpoint(parsed_config.as_ref(), model_dir);
    let keep_gemma3n_bf16 = parsed_config.as_ref().is_some_and(is_gemma3n_model_config);
    // BitNet runs in its native bf16: its squared-ReLU activation overflows the
    // f16 max (65504), so the usual bf16->f16 Apple-Silicon conversion produces
    // NaNs. Keep the whole model bf16 to match the reference.
    let is_bitnet = parsed_config
        .as_ref()
        .is_some_and(|c| c.get("model_type").and_then(|m| m.as_str()) == Some("bitnet"));
    // A per-tensor FP8 checkpoint's `.weight_scale_inv` sidecars are read from
    // their BF16 value in [`rewrite_per_tensor_fp8`], never through f16 (issue
    // #3239): the released scalars sit at 1.35e-4 to 4.8e-4, and anything
    // below about 6.1e-5 becomes an f16 subnormal whose value moves by more
    // than the 1% the scale itself carries.
    let per_tensor_fp8 = parsed_config
        .as_ref()
        .is_some_and(crate::models::per_tensor_fp8_declared);

    // nanochat keeps the residual stream unnormalized (every norm is weightless
    // and only feeds the sublayers), so hidden magnitudes grow past the f16 max
    // of 65504 by layer 16 of d20: measured maxabs 64000 at layer 15, NaN from
    // layer 16 on, and every greedy token id collapses to 0. bf16 has the f32
    // exponent range and matches the reference.
    let is_nanochat = parsed_config
        .as_ref()
        .is_some_and(|c| c.get("model_type").and_then(|m| m.as_str()) == Some("nanochat"));

    // Limite's every norm is a weightless RMSNorm whose epsilon is the
    // activation dtype's `finfo.eps` (bf16 0.0078125, f16 0.00098), and its
    // folded projection scalars round to the weight dtype, so the f16 cast
    // changes the model's arithmetic rather than only its precision. Keep the
    // checkpoint's bf16, as the reference runs it (issue #2360).
    let is_limite = parsed_config
        .as_ref()
        .is_some_and(|c| c.get("model_type").and_then(|m| m.as_str()) == Some("limite"));

    // Decider-2b's output is a calibrated probability, not a token: its
    // per-type temperatures were fitted on the bf16 weights the reference
    // runs, and the f16 cast moves an isolated score level by 2e-3, the
    // parity tolerance (issue #2359). Keep the checkpoint's bf16.
    let is_decider2 = parsed_config
        .as_ref()
        .is_some_and(|c| c.get("model_type").and_then(|m| m.as_str()) == Some("decider2"));
    // ACE-Music's loop constants and initial state are bf16, and its reference
    // runs the decoder in bf16, so an unquantized checkpoint stays bf16 too
    // (#3938).
    let is_ace_music = parsed_config
        .as_ref()
        .is_some_and(|c| crate::models::ace_music_loop::is_ace_music_lm(model_dir, c));

    let mut weights = if is_gemma4 {
        load_gemma4_text_weights(model_dir)?
    } else {
        mlxcel_core::weights::load_weights_from_dir(model_dir)?
    };

    // Apply NVFP4 key normalization and affine repack for Gemma 4 nvfp4
    // checkpoints before tied-embedding sanitization so that lookups succeed
    // and downstream linears stay on quantized_matmul.
    if is_gemma4 {
        // Discard unowned numbered experts before validation and CUDA eval.
        if let Some(filter) = stage {
            crate::distributed::pipeline::partial_loading::drop_experts_outside_stage(
                &mut weights,
                filter,
            );
        }
        sanitize_gemma4_nvfp4_weights(&mut weights, parsed_config.as_ref(), materialized)?;
    } else {
        // mlx-lm's per-expert NVFP4 tensor scales, resolved against the
        // config on the file's own key names before any family sanitizer
        // renames them (issue #2351). Gemma 4 does this in its sanitizer.
        crate::models::switch_layers::apply_native_global_scale_flags(
            &mut weights,
            parsed_config.as_ref(),
        )?;
        if is_modelopt_nvfp4 {
            sanitize_modelopt_nvfp4_weights(&mut weights, parsed_config.as_ref())?;
        }
    }

    let mut is_quantized = false;
    if let Some(config) = parsed_config.as_ref() {
        // Drop k_proj/v_proj/k_norm entries belonging to KV-shared layers
        // before the model constructor tries to load them.  The tensors have
        // already been loaded and materialized by this point; releasing them
        // here prevents the model graph from retaining them and frees their
        // VRAM after load, reducing steady-state memory on large Gemma 4
        // models.  Mirrors upstream mlx-lm PR #1240 (commit df1d3f3).
        if is_gemma4 {
            strip_gemma4_kv_shared_weights(&mut weights, config);
        }
        sanitize_tied_embeddings(&mut weights, config);
        is_quantized = config_has_quantization_metadata(config);
    }

    // Axis A weight-load surgery hook. Runs after sanitization
    // and before precision conversion so transforms observe weights in
    // their final tied/dequantized layout.
    //
    // Resolution order:
    //   1. Explicit `transform` argument — used as-is (test fixtures and
    //      future programmatic callers that want to bypass the global slot).
    //   2. `surgery` feature active + CLI-installed active pipeline —
    //      consulted only when `transform.is_none()`.
    //   3. Baseline — no transform applied; loader produces the same
    //      weight map it did before A1.
    #[cfg(feature = "surgery")]
    let active_pipeline = transform
        .is_none()
        .then(crate::surgery::snapshot_active_pipeline)
        .flatten();
    // Without `surgery` the `None` arm collapses to `None` and clippy calls the
    // match needless. Taking that suggestion would delete the active-pipeline
    // resolution from the default build, where `surgery` is on, so the lint is
    // silenced for the builds that see the collapsed shape instead.
    #[cfg_attr(not(feature = "surgery"), allow(clippy::needless_match))]
    let resolved_transform: Option<&dyn mlxcel_core::weights::WeightTransform> = match transform {
        Some(t) => Some(t),
        None => {
            #[cfg(feature = "surgery")]
            {
                active_pipeline
                    .as_deref()
                    .map(|p: &crate::surgery::SurgeryPipeline| {
                        p as &dyn mlxcel_core::weights::WeightTransform
                    })
            }
            #[cfg(not(feature = "surgery"))]
            {
                None
            }
        }
    };
    if let Some(transform) = resolved_transform {
        let cfg = parsed_config.clone().unwrap_or(Value::Null);
        transform.apply(&mut weights, &cfg)?;
    }

    // Protect the router and decay parameters before the general bf16-to-f16
    // conversion. A direct bf16-to-f32 cast also preserves large exponents.
    if parsed_config
        .as_ref()
        .and_then(|c| c["model_type"].as_str())
        == Some("omoikane")
    {
        for (name, tensor) in &mut weights {
            if [
                ".mlp.gate.weight",
                ".e_score_correction_bias",
                ".A_log",
                ".dt_bias",
            ]
            .iter()
            .any(|suffix| name.ends_with(suffix))
                && mlxcel_core::array_dtype(tensor) == mlxcel_core::dtype::BFLOAT16
            {
                *tensor = mlxcel_core::astype(tensor, mlxcel_core::dtype::FLOAT32);
            }
        }
    }

    // Convert bf16 → f16 on all Apple Silicon for performance. No Apple GPU has
    // native bf16 ALU, so f16 is strictly better for non-quantized weights.
    //
    // Quantized models are intentionally left bf16. The quantized_matmul /
    // gather_qmm kernels consume bf16 scales/biases natively and the activation
    // path stays bf16, so the model is dtype-consistent. Promoting *only* the
    // scales/biases to f16 (leaving activations bf16) created a dtype mismatch
    // that regressed decode 33-41% on M1 Ultra for every bf16-scale checkpoint
    // (qwen3, nemotron, gpt-oss, solar, ...; issue #289). Promoting *all*
    // tensors to f16 instead corrupts models whose activations overflow f16
    // (Apertus xIELU x^2, like BitNet's relu^2). The blank output once
    // attributed to bf16 scales (Apertus-2509) was actually a separate xIELU
    // read_scalar bf16 bug, fixed in the apertus loader; Apertus, Seed-OSS, and
    // every other bf16-scale quant decode correctly with no scale promotion.
    //
    // On CUDA the base policy keeps bf16 (native bf16 ALUs, and the merged
    // overlays/cuda/mlx/dtype.cpp promotion patch already yields a 0-AsType,
    // single-dtype bf16 decode graph). Issue #636 adds an opt-in load-time
    // bf16 -> f16 normalization for the fixed-topology / CUDA-graph-reuse
    // experiment, gated by MLXCEL_CUDA_F16_NORMALIZE and skipped for
    // f16-fragile families (see `cuda_f16_normalize_for_config`). The default
    // stays bf16 so bf16 models remain available unchanged.
    // The quantized guard is lifted for pre-Ampere CUDA only. A quantized
    // checkpoint keeps its packed planes as u32 and is untouched here; what
    // moves is the bf16 side-data (scales, biases, norm weights, embeddings),
    // and moving it is what lets `qmv` instantiate on half_t and `qmm_naive`
    // stop converting every operand. Measured on qwen3.8-27B-4bit: prefill
    // 85.3 s to 4.8 s, decode 118.1 to 49.2 ms/token, with 17 * 23 answered
    // identically and the same token count generated in both dtypes. Ampere and
    // later keep the guard, so their behavior is unchanged.
    if bf16_to_f16_at_load(is_quantized, parsed_config.as_ref())
        && !is_bitnet
        && !is_nanochat
        && !is_limite
        && !is_decider2
        && !is_ace_music
    {
        let had_bf16 = if per_tensor_fp8 {
            convert_bf16_weights_with_keep(&mut weights, crate::models::is_per_tensor_fp8_sidecar)
        } else if keep_gemma3n_bf16 {
            convert_bf16_weights_with_keep(&mut weights, gemma3n_bf16_key)
        } else {
            convert_bf16_weights(&mut weights)
        };
        if had_bf16 {
            warn_bf16_precision();
        }
    }

    // This runs after transforms and dtype normalization so markers describe
    // the final production prefixes constructors consume. The helper also
    // recovers ModelOpt metadata from `hf_quant_config.json` when config.json
    // does not carry it.
    annotate_dense_fp4_execution(&mut weights, parsed_config.as_ref(), Some(model_dir))?;

    Ok(weights)
}

/// Whether bf16 tensors should be cast to f16 when loading this checkpoint.
///
/// Single source of truth for the load-time dtype policy. Every load path calls
/// this: `load_text_weights` here, `loading::vlm::finish_vlm_weights_common`
/// for every VLM family, and `embeddings::loader::load_embedding_weights`. Do
/// not re-implement the rule at a call site. Each site that previously owned a
/// copy drifted, which is how CUDA stayed on bf16 for VLM and embedding models
/// long after the text path gained an opt-in.
///
/// The one predicate underneath all three arms is "does this device execute
/// bf16 natively", not "which vendor is this". That is worth stating because
/// the arms do not look alike, and the reason is historical rather than
/// technical: this conversion was originally written for the Apple Silicon
/// generations that cannot execute bf16, back when the project targeted Apple
/// Silicon only. CUDA, VLM, and embedding support each arrived later and each
/// grew its own copy of the decision. So the Apple arm is the original rule
/// preserved verbatim, and the CUDA arms are the same question asked of
/// hardware the original author had no reason to consider. Read the ordering
/// as sediment, not as a hierarchy.
///
/// Apple Silicon keeps its long-standing behavior: no Apple GPU has a native
/// bf16 ALU, Metal's `bfloat` is storage-only, so bf16 is converted unless the
/// checkpoint is quantized.
///
/// Pre-Ampere CUDA (sm_70 Volta, sm_75 Turing) is the same hardware situation
/// and is converted by default, quantized checkpoints included. Those parts
/// have no bf16 ALU, no bf16 tensor-core atom, and no cuBLAS bf16 GEMM, so a
/// bf16 operand is converted rather than executed. Measured on a Tesla V100
/// with qwen3.8-27B-4bit: prefill 85.3 s against 4.8 s, decode 118.1 against
/// 49.2 ms per token, with `qmm_naive` spending 199.1 s against 11.4 s over an
/// identical 994 launches. A quantized checkpoint keeps its packed planes as
/// u32; only the bf16 side-data moves. `MLXCEL_CUDA_F16_NORMALIZE=0` opts out.
///
/// Ampere and later keep the opt-in behavior from issue #636, because there
/// bf16 is native and the promotion patch already yields a single-dtype graph.
/// Human-readable reason for a load-time bf16 -> f16 conversion, for the
/// message printed to the user. Mirrors the arms of [`bf16_to_f16_at_load`].
fn bf16_conversion_reason() -> &'static str {
    match mlxcel_core::hardware::cuda_compute_capability() {
        Some((major, minor)) if major < 8 => {
            if major == 7 && minor >= 5 {
                "Turing (sm_75), which has no native bf16"
            } else {
                "Volta (sm_70), which has no native bf16"
            }
        }
        Some(_) => "CUDA f16 normalization (MLXCEL_CUDA_F16_NORMALIZE)",
        None => "Apple Silicon fp16 optimization",
    }
}

pub fn is_embedding_gemma2_config(config: &Value) -> bool {
    let mt = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    if matches!(mt, "embedding_gemma2" | "embedding_gemma2_text") {
        return true;
    }
    config
        .get("architectures")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("architectures"))
        })
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs
                .iter()
                .filter_map(Value::as_str)
                .any(|a| a == "EmbeddingGemma2Model")
        })
}

/// Whether `config` describes an Inkling 2 checkpoint (`inkling2`,
/// `inkling2_loop`, or their `_text` towers).
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_inkling2_config(config: &Value) -> bool {
    let is_inkling2 = |model_type: Option<&str>| {
        matches!(
            model_type,
            Some("inkling2" | "inkling2_loop" | "inkling2_text" | "inkling2_loop_text")
        )
    };
    is_inkling2(config.get("model_type").and_then(Value::as_str))
        || is_inkling2(
            config
                .get("text_config")
                .and_then(|text| text.get("model_type"))
                .and_then(Value::as_str),
        )
}

/// Whether `config` describes a Talkie checkpoint (`model_type: talkie`).
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_talkie_config(config: &Value) -> bool {
    config.get("model_type").and_then(Value::as_str) == Some("talkie")
}

/// Whether `config` describes a Mellum target (`mellum`) or its split MTP head
/// (`mellum_mtp`), which has to run in the target's dtype.
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_mellum_config(config: &Value) -> bool {
    matches!(
        config.get("model_type").and_then(Value::as_str),
        Some("mellum" | "mellum_mtp")
    )
}

/// Whether `config` describes a Ricursive (Ripple) checkpoint
/// (`model_type: ricursive`).
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_ricursive_config(config: &Value) -> bool {
    config.get("model_type").and_then(Value::as_str) == Some("ricursive")
}

/// Whether `config` describes an Inkling checkpoint: the HMLP-wrapped
/// `inkling_mm_model`, the standalone `inkling` text model, or a config whose
/// `text_config` is `inkling_text`. `inkling2` is a different family.
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_inkling_config(config: &Value) -> bool {
    let is_inkling = |model_type: Option<&str>| {
        matches!(
            model_type,
            Some("inkling" | "inkling_mm_model" | "inkling_text")
        )
    };
    is_inkling(config.get("model_type").and_then(Value::as_str))
        || is_inkling(
            config
                .get("text_config")
                .and_then(|text| text.get("model_type"))
                .and_then(Value::as_str),
        )
}

fn is_sapiens2_config(config: &Value) -> bool {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|architectures| {
            architectures
                .iter()
                .filter_map(Value::as_str)
                .any(|name| name.starts_with("Sapiens2"))
        })
        || (config.get("backbone_config").is_some()
            && config.get("head_config").is_some()
            && config
                .get("task")
                .and_then(Value::as_str)
                .is_some_and(|task| {
                    matches!(task, "pose" | "seg" | "normal" | "pointmap" | "matting")
                }))
}

pub fn bf16_to_f16_at_load(is_quantized: bool, config: Option<&Value>) -> bool {
    // Measurement instrument for dtype-policy A/B runs, not a supported
    // configuration: it loads every checkpoint uniformly bf16. This is what
    // found the Gemma3n mixture cost documented on `gemma3n_bf16_key`, and the
    // control that says the win there is the uniformity rather than the dtype,
    // since on families with no forced-bf16 subset the two land within noise.
    // f16 stays the default for everything else.
    if std::env::var("MLXCEL_KEEP_BF16").is_ok() {
        return false;
    }
    // EmbeddingGemma 2 specifies BFloat16-only execution: float16 overflows its
    // activation dynamic range across the PLE + bidirectional Gemma 4 stack.
    if config.is_some_and(is_embedding_gemma2_config) {
        return false;
    }
    // Published Sapiens2 checkpoints are bf16. An authentic upstream pose
    // comparison found that converting them to f16 moves 15 of 308 decoded
    // keypoints beyond the family's 1.5 px parity bound (maximum 1671.9 px).
    // Keep the family uniform in its checkpoint dtype on every backend so the
    // default CLI path preserves the published output.
    if config.is_some_and(is_sapiens2_config) {
        return false;
    }
    // Inkling stays in its checkpoint dtype (issue #1549). The native
    // `thinkingmachines/Inkling-Small-NVFP4` export declares its quantization
    // only in the `hf_quant_config.json` sidecar, so it read as unquantized
    // and its bf16 dense weights were cast to f16; every greedy token then
    // decoded to id 0 on an M3 Ultra, while the same checkpoint loaded bf16
    // matched mlx-vlm. Affine MLX conversions already stay bf16 as quantized
    // checkpoints, and the f32 community checkpoints have no bf16 to convert.
    if config.is_some_and(is_inkling_config) {
        return false;
    }
    // Inkling 2 is the same case (issue #3228): the native Mini export declares
    // `quantization_config: {modelopt, NVFP4}` but no MLX `quantization` block,
    // and mlx-vlm keeps its bf16 dense weights, f32 queries and f32 router.
    if config.is_some_and(is_inkling2_config) {
        return false;
    }
    // Talkie stays in its checkpoint dtype (issue #2370). Its weightless norms
    // leave the sublayer inputs unit-RMS while the learned branch gains are
    // tiny in the early blocks, so the raw branches run far past the f16 max
    // of 65504: on the 13B instruct model, block 14's SwiGLU product reaches
    // 1.46e5 and its MLP output 3.36e5 before the 0.024 `mlp_gain`, measured
    // with mlx-lm on bf16. An f16 load overflows those to inf.
    if config.is_some_and(is_talkie_config) {
        return false;
    }
    // Mellum 2 stays in its checkpoint dtype: in f16 its logits are NaN and it
    // generates nothing.
    if config.is_some_and(is_mellum_config) {
        return false;
    }
    // Ricursive (Ripple, issue #3224) stays in its checkpoint dtype. mlx-vlm
    // runs it in bf16, and its `value_res_lambda` scalars must stay f32 or
    // bf16: an f16 cast made the loader refuse every layer. The residual
    // stream also carries the 71.55 `embed_scale` through 80 layers.
    if config.is_some_and(is_ricursive_config) {
        return false;
    }
    if pre_ampere_cuda() {
        // Quantized checkpoints included, unlike every other arm: the packed
        // planes are u32 and do not move, so only the bf16 side-data converts,
        // and that side-data is what the pre-Ampere penalty is paid on.
        return cuda_f16_normalize_for_config(config);
    }
    if should_convert_bf16_to_f16() {
        return !is_quantized;
    }
    cuda_f16_normalize_for_config(config) && !is_quantized
}

/// True when opt-in CUDA load-time bf16 -> f16 normalization applies to this
/// model (issue #636).
///
/// CUDA-only and default-off. Metal / Apple Silicon is driven by
/// [`should_convert_bf16_to_f16`] and is unaffected. Returns true only when:
/// - the MLX CUDA backend is active at runtime, and
/// - `MLXCEL_CUDA_F16_NORMALIZE` is set to a truthy value (opt-in; unset or a
///   falsy value keeps bf16 so bf16 models remain available), and
/// - the model is not on the conservative f16-fragile exception list.
fn cuda_f16_normalize_for_config(config: Option<&Value>) -> bool {
    if !mlxcel_core::cuda_is_available() {
        return false;
    }
    // Pre-Ampere CUDA flips the default. The comment above says the base CUDA
    // policy keeps bf16 because the hardware has "native bf16 ALUs", and that
    // premise is false below compute capability 8.0: sm_70 and sm_75 have no
    // bf16 ALU, no bf16 tensor-core atom, and no cuBLAS bf16 GEMM, so every
    // bf16 operand is converted rather than executed. Measured on a Tesla V100
    // (see docs/benchmark_results/): `qmm_naive` spends 199.1 s against 11.4 s
    // over an identical 994 launches purely on operand conversion in its inner
    // loop, a 17.5x penalty, and end-to-end prefill on qwen3.8-27B-4bit goes
    // from 85.3 s to 4.8 s. Decode gains 2.40x through `qmv`. Ampere and later
    // are untouched: they keep the opt-in behavior this function shipped with.
    if pre_ampere_cuda() {
        if env_flag_disabled("MLXCEL_CUDA_F16_NORMALIZE") {
            return false;
        }
        // Measurement instrument for the pre-Ampere fragile-list question, not
        // a shipping knob. The list arrived in #732 for Ampere and later, where
        // the commit's own words are that f16 yields "no AsType reduction and
        // no throughput gain": with zero upside, excluding a family on a
        // suspicion costs nothing, and no fragile family was ever actually run
        // in f16 there. Below sm_80 the upside is 17.9x on prefill, so the
        // same suspicion has to be paid for. This flag forces conversion so the
        // suspicion can be tested instead of inherited.
        if env_flag_enabled("MLXCEL_CUDA_F16_FRAGILE") {
            return true;
        }
        return !config.is_some_and(is_f16_fragile_below_ampere);
    }
    if !env_flag_enabled("MLXCEL_CUDA_F16_NORMALIZE") {
        return false;
    }
    !config.is_some_and(is_f16_fragile_family)
}

/// True on a CUDA device below compute capability 8.0 (Volta, Turing), which
/// have no bf16 hardware of any kind.
///
/// The boundary is 8.0 rather than 7.0 because Turing shares Volta's situation
/// here: `cute/arch/mma_sm70.hpp` and `mma_sm75.hpp` carry no BF16 MMA atom and
/// CUDA's own `cuda_bf16.hpp` guards its arithmetic on `__CUDA_ARCH__ >= 800`.
/// The tensor-core *atom* boundary is a different, three-way split and is not
/// this predicate's business; see the Turing follow-up issue.
fn pre_ampere_cuda() -> bool {
    matches!(
        mlxcel_core::hardware::cuda_compute_capability(),
        Some((major, _)) if major < 8
    )
}

/// Parse a boolean-ish environment flag as an explicit *opt out*. Unlike
/// [`env_flag_enabled`], an unset variable is false here, so a default-on
/// policy stays on until someone turns it off.
fn env_flag_disabled(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        let v = raw.trim();
        v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Parse a boolean-ish environment flag. Unset, empty, `0`, `false`, `off`, and
/// `no` (any case) are false; anything else is true.
fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        let v = raw.trim();
        !(v.is_empty()
            || v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no"))
    })
}

/// Conservative f16-fragile family check for CUDA f16 normalization.
///
/// f16's narrow dynamic range (max ~65504) clips wide-range activations and
/// softcapped logits, so these families keep bf16 even when normalization is
/// requested. Detection is heuristic (softcap/logit-scale config keys plus a
/// known-family substring list): families it does not recognize are treated
/// as healthy and normalized, which is why the whole path stays opt-in and
/// default-off. Extend the list when a new fragile family surfaces.
/// The f16-fragile verdict as it applies below compute capability 8.0.
///
/// A positive list rather than the sm_80+ list minus exemptions, because every
/// family on that list has now been measured here and only one of them breaks.
///
/// The list arrived in #732 for Ampere and later, where that commit records f16
/// as yielding "no AsType reduction and no throughput gain". With no upside,
/// excluding a family on a suspicion costs nothing, and that PR's test plan ran
/// no fragile family in f16 at all. Below sm_80 the exclusion costs about 1.6x
/// on decode, so each entry was measured on a Tesla V100 against wikitext-2,
/// f16 against bf16, at the sample sizes noted:
///
/// - **Apertus** (`apertus`, xIELU squares its input): f16 produces NaN at
///   every one of 508 scored positions from the first token, while bf16 scores
///   24.27 with none. This is the entry the list was right about, and the
///   mechanism is the reason: squaring grows a value past f16's 65504 into inf,
///   and a subtraction of infinities is NaN. **Stays fragile.**
/// - **Gemma** (`gemma*`, final-logit softcapping): perplexity moves +0.09% over
///   10208 tokens with no non-finite value, decode goes 6.12 to 9.79 tok/s, and
///   output holds across four prompts at 200 greedy tokens. Softcapping is
///   `tanh(x / c) * c`, which bounds a value rather than growing it, the
///   opposite of what exhausts an f16 exponent. **Not fragile.**
/// - **gpt-oss** (`gpt_oss`, "wide dynamic range"): over 10208 tokens the two
///   window sizes disagree in sign, +3.92% at 128 and -0.95% at 512, for a
///   token-weighted -0.02% and no non-finite value. A 508-token sample had
///   shown +3.83% and looked systematic; it was one short window. **Not
///   fragile.**
/// - **Cohere/Command-R** (`cohere*`, `command*`, `logit_scale`): the argument
///   here needs no conversion at all. `c4ai-command-r7b-12-2024-4bit` ships 483
///   F16 tensors and zero bf16, so it already executes in f16 on every backend
///   while the list claims f16 is unsafe for it, and it scores 20.25 and 13.15
///   at the two windows with no non-finite value. The shipping configuration
///   contradicts the entry. **Not fragile.**
///
/// The generic `softcap` / `logit_scale` config triggers are dropped here too.
/// Both families that carry them, Gemma and Cohere, measured clean, and the
/// mechanism explains why: a cap bounds the value it is applied to.
///
/// A family this list does not know, whose activations genuinely grow, would
/// convert and could produce the Apertus failure. `MLXCEL_CUDA_F16_NORMALIZE=0`
/// is the way out, and the perplexity harness fails on a single non-finite
/// value precisely so that such a family is caught rather than shipped.
fn is_f16_fragile_below_ampere(config: &Value) -> bool {
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    // Squaring activations and an unnormalized residual stream are the measured
    // failures. BitNet's relu^2 is not listed because the text loader excludes
    // it separately through `is_bitnet`; nanochat is listed here as well as
    // excluded through `is_nanochat`, since its residual overflows f16.
    // Limite is listed for its dtype-dependent norm epsilon (#2360).
    const MEASURED_FRAGILE: &[&str] = &["apertus", "nanochat", "limite"];
    MEASURED_FRAGILE
        .iter()
        .any(|needle| model_type.contains(needle))
}

fn is_f16_fragile_family(config: &Value) -> bool {
    // Softcap / logit-scaling config keys imply wide dynamic range. Checked
    // at the top level and under `text_config`, mirroring the `model_type`
    // fallback below, so nested multimodal configs are not a blind spot.
    for key in [
        "attn_logit_softcapping",
        "final_logit_softcapping",
        "logit_softcapping",
        "logits_soft_cap",
        "logit_scale",
    ] {
        let capped = |c: &Value| {
            c.get(key)
                .and_then(Value::as_f64)
                .is_some_and(|v| v != 0.0 && v != 1.0)
        };
        if capped(config) || config.get("text_config").is_some_and(capped) {
            return true;
        }
    }
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    // Gemma (norms + softcap), Cohere/Command-R (logit scale), Apertus (xIELU
    // x^2), and gpt-oss (wide dynamic range) are the known-fragile families.
    const FRAGILE_SUBSTRINGS: &[&str] = &[
        "gemma", "cohere", "command", "apertus", "gpt_oss", "gpt-oss",
    ];
    FRAGILE_SUBSTRINGS
        .iter()
        .any(|needle| model_type.contains(needle))
}

/// Returns true when bf16 tensors should be cast to f16 at load time.
///
/// All Apple Silicon GPUs (M1–M5) lack native bf16 ALU hardware.  Metal's
/// `bfloat` type is storage-only — arithmetic is emulated via f32
/// upcast/truncate, yielding f32 throughput.  f16 is strictly better:
/// - M3/M4: fp16 co-issue provides ~2x compute throughput over bf16/f32.
/// - M1/M2: fp16 and fp32 have identical throughput, no penalty from converting.
/// - M5: already benefits from conversion (crash avoidance + performance).
///
/// Non-Apple backends (Unknown silicon_gen) keep bf16 as-is.
pub(crate) fn should_convert_bf16_to_f16() -> bool {
    let hw = mlxcel_core::hardware::get_hardware();
    hw.is_apple_silicon()
}

fn is_gemma3n_model_config(config: &Value) -> bool {
    config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type == "gemma3n")
        || config
            .get("text_config")
            .and_then(|text_config| text_config.get("model_type"))
            .and_then(Value::as_str)
            .is_some_and(|model_type| model_type == "gemma3n" || model_type == "gemma3n_text")
}

/// Return true for every Gemma3n tensor: this family stays bf16 end to end.
///
/// The policy used to keep only the language MLP bf16 and convert the rest to
/// f16, which left one checkpoint holding both dtypes. MLX promotes f16 with
/// bf16 to f32, so every boundary between the kept MLP and its f16 neighbours
/// promoted, and the decode path read promoted weights the whole way down.
/// Keeping the checkpoint uniform removes those boundaries.
///
/// Measured on M5 Max, gemma3n-e4b-bf16, 273-token prompt with an image and
/// 128 generated: decode 38.02 to 47.48 tok/s (1.25x) and prefill 2143 to 2371
/// tok/s, against mlx-vlm at 48.72 and 1207. Decode goes from 78% of the
/// reference to 97% while prefill stays about 1.95x ahead of it.
///
/// This is specific to Gemma3n, and it is not a claim that bf16 beats f16. A
/// control on models with no forced-bf16 subset found the two dtypes within
/// noise of each other on the same hardware: qwen2.5-0.5b-bf16 401.8 against
/// 397.3 tok/s, llama-3.1-8b-bf16 33.07 against 33.02. What costs is the
/// mixture, not the dtype, so every other family keeps converting to f16.
///
/// Used by: load_text_weights, load_vlm_weights_common
#[must_use]
pub fn gemma3n_bf16_key(_key: &str) -> bool {
    true
}

/// Emit a one-line stderr note when a full-precision bf16 model is loaded,
/// unless suppressed by `MLXCEL_NO_PRECISION_WARNING` env var.
///
/// Used by: load_text_weights, load_vlm_weights_common
pub fn warn_bf16_precision() {
    if std::env::var("MLXCEL_NO_PRECISION_WARNING").is_err() {
        eprintln!(
            "Note: This model uses bf16 weights. On Apple Silicon, quantized models (4bit/8bit) are significantly faster. Consider using a quantized variant from mlx-community."
        );
    }
}

/// Cast every bf16 tensor in the weight map to f16.
///
/// Returns `true` if any bf16 tensors were found and converted, `false` otherwise.
///
/// Used by: load_text_weights, load_vlm_weights_common, Florence-2 (called
/// directly from `Florence2Model::load`, `Florence2TextModel::load`, and
/// `Florence2DaViT::load`, each of which skips the conversion when the
/// checkpoint declares quantization metadata), and Whisper
/// (`WhisperModel::load`, which skips it when `config.json` declares a
/// non-null MLX `quantization` block)
#[must_use]
pub fn convert_bf16_weights(weights: &mut mlxcel_core::weights::WeightMap) -> bool {
    convert_bf16_weights_with_keep(weights, |_| false)
}

/// Cast bf16 tensors to f16, except keys selected by a model-specific policy.
///
/// Returns `true` if any bf16 tensors were found, whether converted or kept.
///
/// Used by: load_text_weights, load_vlm_weights_common, load_internvl_vlm,
/// load_plamo2_vl
#[must_use]
pub fn convert_bf16_weights_with_keep<F>(
    weights: &mut mlxcel_core::weights::WeightMap,
    keep_bf16: F,
) -> bool
where
    F: Fn(&str) -> bool,
{
    let bf16_keys: Vec<String> = weights
        .iter()
        .filter(|(_, v)| mlxcel_core::array_dtype(v) == mlxcel_core::dtype::BFLOAT16)
        .map(|(k, _)| k.clone())
        .collect();

    if bf16_keys.is_empty() {
        return false;
    }

    let (keep_keys, convert_keys): (Vec<_>, Vec<_>) =
        bf16_keys.into_iter().partition(|key| keep_bf16(key));

    if !convert_keys.is_empty() {
        // The message used to say "for Apple Silicon fp16 optimization"
        // unconditionally, which dates from when that was the only backend
        // this conversion ran on. It now also runs on pre-Ampere CUDA, where
        // that wording is simply wrong, so name the device that actually
        // triggered it.
        eprintln!(
            "Converting {} bf16 weight tensors to f16 for {}.",
            convert_keys.len(),
            bf16_conversion_reason()
        );
        for key in convert_keys {
            if let Some(tensor) = weights.get(&key) {
                let converted = mlxcel_core::astype(tensor, mlxcel_core::dtype::FLOAT16);
                // Materialize the cast now so decode graphs consume f16
                // weights directly instead of carrying a bf16->f16 astype
                // node through every projection.
                mlxcel_core::eval(&converted);
                weights.insert(key, converted);
            }
        }
    }

    if !keep_keys.is_empty() {
        eprintln!(
            "Keeping {} bf16 weight tensors for a model-specific precision policy.",
            keep_keys.len()
        );
        for key in keep_keys {
            if let Some(tensor) = weights.get(&key) {
                mlxcel_core::eval(tensor);
            }
        }
    }

    true
}

/// Sanitize config JSON string by replacing non-standard JSON values. Shared
/// with the OpenXLA path through the backend-neutral spec crate (#4203).
pub use mlxcel_model_spec::config::{sanitize_config_json, sanitize_config_json_bytes};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_scale_retention_probes_only_numbered_experts_when_needed() {
        let metadata = crate::models::fp4_metadata::Fp4CheckpointMetadata::default();
        for dense in [false, true] {
            for routed in [false, true] {
                for (prefix, expert) in [
                    ("layer.mlp.gate_proj", false),
                    ("layer.experts.12.down_proj", true),
                    ("layer.experts.shared.up_proj", false),
                ] {
                    let mut probed = false;
                    let keep = keep_static_input_scale(&metadata, prefix, dense, || {
                        probed = true;
                        routed
                    })
                    .unwrap();
                    assert_eq!(keep, dense || (expert && routed));
                    assert_eq!(probed, !dense && expert);
                }
            }
        }

        let weight_only = crate::models::fp4_metadata::Fp4CheckpointMetadata::from_config(Some(
            &serde_json::json!({
                "quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}
            }),
        ))
        .unwrap();
        for dense in [false, true] {
            for routed in [false, true] {
                let keep_dense = keep_static_input_scale(
                    &weight_only,
                    "model.layers.0.mlp.gate_proj",
                    dense,
                    || panic!("dense projection must not probe the routed backend"),
                )
                .unwrap();
                assert_eq!(keep_dense, dense);

                let mut probed = false;
                let keep_expert = keep_static_input_scale(
                    &weight_only,
                    "model.layers.0.experts.0.gate_proj",
                    dense,
                    || {
                        probed = true;
                        routed
                    },
                )
                .unwrap();
                assert_eq!(keep_expert, dense || routed);
                assert_eq!(probed, !dense);
            }
        }
    }

    fn validation_triplet(
        block_scales: mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
        tensor_scale: f32,
    ) -> mlxcel_core::weights::WeightMap {
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "layer.weight".into(),
            mlxcel_core::from_bytes(&[0x22; 16], &[2, 8], mlxcel_core::dtype::UINT8),
        );
        weights.insert("layer.weight_scale".into(), block_scales);
        weights.insert(
            "layer.weight_scale_2".into(),
            mlxcel_core::from_slice_f32(&[tensor_scale], &[]),
        );
        weights
    }

    #[test]
    fn nvfp4_validation_distinguishes_zero_blocks_from_invalid_weight_scales() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let prefixes = ["layer".to_string()];
        let zero_blocks = mlxcel_core::from_slice_f32(&[0.0, 1.0], &[2, 1]);
        assert!(
            validate_nvfp4_triplets(&validation_triplet(zero_blocks, 1.0), &prefixes).is_ok(),
            "an all-zero weight block is representable"
        );

        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            let blocks = mlxcel_core::from_slice_f32(&[1.0, invalid], &[2, 1]);
            let error = validate_nvfp4_triplets(&validation_triplet(blocks, 1.0), &prefixes)
                .expect_err("invalid block scale");
            assert!(error.contains("weight_scale"), "{error}");
        }
        for invalid in [0.0, f32::NAN, f32::INFINITY, -1.0] {
            let blocks = mlxcel_core::from_slice_f32(&[0.0, 1.0], &[2, 1]);
            let error = validate_nvfp4_triplets(&validation_triplet(blocks, invalid), &prefixes)
                .expect_err("invalid tensor scale");
            assert!(error.contains("weight_scale_2"), "{error}");
        }
        let raw_nan = mlxcel_core::from_bytes(&[0x38, 0x7f], &[2, 1], mlxcel_core::dtype::UINT8);
        let error = validate_nvfp4_triplets(&validation_triplet(raw_nan, 1.0), &prefixes)
            .expect_err("E4M3 NaN code");
        assert!(error.contains("weight_scale"), "{error}");
    }

    #[test]
    fn sapiens2_configs_require_bf16_fidelity() {
        let modern = serde_json::json!({
            "architectures": ["Sapiens2ForPoseEstimation"]
        });
        let legacy = serde_json::json!({
            "task": "seg",
            "backbone_config": {},
            "head_config": {}
        });
        assert!(is_sapiens2_config(&modern));
        assert!(is_sapiens2_config(&legacy));
        assert!(!bf16_to_f16_at_load(false, Some(&modern)));
        assert!(!bf16_to_f16_at_load(false, Some(&legacy)));
    }

    /// Inkling keeps its checkpoint dtype even when its config carries no MLX
    /// quantization block, the shape of the native NVFP4 export whose
    /// quantization lives in `hf_quant_config.json` (issue #1549).
    #[test]
    fn inkling_configs_keep_checkpoint_dtype() {
        let nvfp4 = serde_json::json!({
            "model_type": "inkling_mm_model",
            "text_config": {"hidden_size": 4096}
        });
        let text = serde_json::json!({"model_type": "inkling"});
        let nested = serde_json::json!({
            "model_type": "custom_wrapper",
            "text_config": {"model_type": "inkling_text"}
        });
        let other = serde_json::json!({"model_type": "inkling2"});
        assert!(is_inkling_config(&nvfp4));
        assert!(is_inkling_config(&text));
        assert!(is_inkling_config(&nested));
        assert!(!is_inkling_config(&other));
        for config in [&nvfp4, &text, &nested] {
            assert!(!bf16_to_f16_at_load(false, Some(config)));
        }
    }

    /// The native Inkling 2 Mini export has no MLX quantization block either
    /// (issue #3228); its bf16 dense weights must stay bf16.
    #[test]
    fn inkling2_configs_keep_checkpoint_dtype() {
        let mini = serde_json::json!({
            "model_type": "inkling2_loop",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        });
        let small = serde_json::json!({"model_type": "inkling2"});
        let text = serde_json::json!({"text_config": {"model_type": "inkling2_loop_text"}});
        for config in [&mini, &small, &text] {
            assert!(is_inkling2_config(config));
            assert!(!is_inkling_config(config));
            assert!(!bf16_to_f16_at_load(false, Some(config)));
        }
        assert!(!is_inkling2_config(
            &serde_json::json!({"model_type": "inkling"})
        ));
    }

    /// Talkie's raw MLP branch overflows f16 (issue #2370), so every backend
    /// keeps the checkpoint dtype, quantized packs included.
    #[test]
    fn talkie_configs_keep_checkpoint_dtype() {
        let talkie = serde_json::json!({
            "model_type": "talkie",
            "architectures": ["TalkieForCausalLM"],
            "quantization": {"group_size": 64, "bits": 4}
        });
        assert!(is_talkie_config(&talkie));
        assert!(!is_talkie_config(
            &serde_json::json!({"model_type": "llama"})
        ));
        assert!(!bf16_to_f16_at_load(false, Some(&talkie)));
        assert!(!bf16_to_f16_at_load(true, Some(&talkie)));
    }

    /// Mellum 2 produces NaN logits in f16, so the target and its MTP head
    /// both keep the checkpoint dtype.
    #[test]
    fn mellum_configs_keep_checkpoint_dtype() {
        let target = serde_json::json!({
            "model_type": "mellum",
            "architectures": ["MellumForCausalLM"]
        });
        let head = serde_json::json!({"model_type": "mellum_mtp"});
        for config in [&target, &head] {
            assert!(is_mellum_config(config));
            assert!(!bf16_to_f16_at_load(false, Some(config)));
        }
        assert!(!is_mellum_config(
            &serde_json::json!({"model_type": "llama"})
        ));
    }

    /// Ricursive keeps its checkpoint dtype (issue #3224) on every arm that
    /// would otherwise cast: Apple Silicon for unquantized checkpoints, and
    /// on CUDA the `MLXCEL_CUDA_F16_NORMALIZE` opt-in (pre-Ampere parts also
    /// cast quantized ones). The opt-in is set here so the CUDA arm is
    /// exercised on Ampere and later too.
    #[test]
    fn ricursive_configs_keep_checkpoint_dtype() {
        let _guard = crate::test_support::env_lock::env_lock();
        let saved: Vec<(&str, Option<std::ffi::OsString>)> =
            ["MLXCEL_CUDA_F16_NORMALIZE", "MLXCEL_KEEP_BF16"]
                .into_iter()
                .map(|name| (name, std::env::var_os(name)))
                .collect();
        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::set_var("MLXCEL_CUDA_F16_NORMALIZE", "1");
            std::env::remove_var("MLXCEL_KEEP_BF16");
        }
        let ripple = serde_json::json!({
            "model_type": "ricursive",
            "architectures": ["RicursiveForCausalLM"]
        });
        let quantized = serde_json::json!({
            "model_type": "ricursive",
            "quantization": {"group_size": 64, "bits": 4}
        });
        let unquantized = !bf16_to_f16_at_load(false, Some(&ripple));
        let packed = !bf16_to_f16_at_load(true, Some(&quantized));
        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            for (name, value) in saved {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
        assert!(is_ricursive_config(&ripple));
        assert!(!is_ricursive_config(
            &serde_json::json!({"model_type": "exaone4"})
        ));
        assert!(unquantized, "an unquantized Ripple checkpoint was cast");
        assert!(packed, "a quantized Ripple checkpoint was cast");
    }

    #[test]
    fn gemma4_group_size_reads_modelopt_config_groups() {
        let config = serde_json::json!({
            "model_type": "gemma4",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {
                    "group_0": {
                        "weights": {
                            "num_bits": 4,
                            "type": "float",
                            "group_size": 16
                        }
                    }
                }
            }
        });

        assert_eq!(gemma4_configured_group_size(Some(&config)), 16);
    }

    #[test]
    fn gemma4_group_size_prefers_text_quantization() {
        let config = serde_json::json!({
            "model_type": "gemma4",
            "quantization": { "group_size": 64 },
            "text_config": {
                "quantization": { "group_size": 32 }
            }
        });

        assert_eq!(gemma4_configured_group_size(Some(&config)), 32);
    }

    #[test]
    fn gemma4_bits_reads_modelopt_num_bits() {
        let config = serde_json::json!({
            "model_type": "gemma4",
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {
                    "group_0": {
                        "weights": {
                            "num_bits": 4,
                            "type": "float",
                            "group_size": 16
                        }
                    }
                }
            }
        });

        assert_eq!(gemma4_configured_bits(Some(&config)), 4);
    }

    /// Review follow-up for issue #693/#697: `MLXCEL_NVFP4_DENSE_REPACK` must
    /// match its truthy values case-insensitively, so `TRUE`/`On`/`YES` work
    /// the same as the documented lowercase forms.
    #[test]
    fn nvfp4_dense_repack_forced_matches_case_insensitively() {
        // `std::env::set_var`/`remove_var` mutate process-global state, so
        // serialize through the crate-wide env_lock (see
        // `crate::test_support::env_lock` for why a per-module lock is not
        // enough).
        let _guard = crate::test_support::env_lock::env_lock();

        for value in ["1", "TRUE", "On", "YES", "  true  "] {
            // SAFETY: tests are serialized through `env_lock`.
            unsafe {
                std::env::set_var("MLXCEL_NVFP4_DENSE_REPACK", value);
            }
            assert!(
                nvfp4_dense_repack_forced(),
                "{value:?} should be recognized as a truthy override"
            );
        }

        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::set_var("MLXCEL_NVFP4_DENSE_REPACK", "no");
        }
        assert!(!nvfp4_dense_repack_forced());

        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::remove_var("MLXCEL_NVFP4_DENSE_REPACK");
        }
        assert!(!nvfp4_dense_repack_forced());
    }

    /// Issue #694: `MLXCEL_NVFP4_NATIVE_REPACK` must match its truthy values
    /// case-insensitively, exactly like `MLXCEL_NVFP4_DENSE_REPACK` above.
    #[test]
    fn nvfp4_native_repack_forced_matches_case_insensitively() {
        // `std::env::set_var`/`remove_var` mutate process-global state, so
        // serialize through the crate-wide env_lock (see
        // `crate::test_support::env_lock` for why a per-module lock is not
        // enough).
        let _guard = crate::test_support::env_lock::env_lock();

        for value in ["1", "TRUE", "On", "YES", "  true  "] {
            // SAFETY: tests are serialized through `env_lock`.
            unsafe {
                std::env::set_var("MLXCEL_NVFP4_NATIVE_REPACK", value);
            }
            assert!(
                nvfp4_native_repack_forced(),
                "{value:?} should be recognized as a truthy override"
            );
        }

        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::set_var("MLXCEL_NVFP4_NATIVE_REPACK", "no");
        }
        assert!(!nvfp4_native_repack_forced());

        // SAFETY: tests are serialized through `env_lock`.
        unsafe {
            std::env::remove_var("MLXCEL_NVFP4_NATIVE_REPACK");
        }
        assert!(!nvfp4_native_repack_forced());
    }

    fn route_of(
        backend: mlxcel_core::hardware::GpuBackendKind,
        native_forced: bool,
        dense_forced: bool,
    ) -> Nvfp4RepackStrategy {
        nvfp4_repack_strategy(backend, native_forced, dense_forced)
            .expect("every backend in the table has an NVFP4 route")
            .strategy
    }

    /// Issue #694: `nvfp4_repack_strategy` is a pure function of
    /// `(backend, native_forced, dense_forced)`, so this exercises the full
    /// matrix directly without touching env vars or the host's backend. It runs
    /// identically on every host. Issue #1806 replaced the CUDA build flag with
    /// the runtime backend; the Metal and CUDA rows are the pre-#1806 matrix
    /// unchanged.
    #[test]
    fn nvfp4_repack_strategy_matrix() {
        use Nvfp4RepackStrategy::*;
        use mlxcel_core::hardware::GpuBackendKind::{Cuda, Metal};

        // Default behavior (both overrides unset): issue #705 extends the CUDA
        // direct transcode default to non-CUDA after the prefill gap recovery.
        assert_eq!(route_of(Cuda, false, false), DirectTranscode);
        assert_eq!(route_of(Metal, false, false), DirectTranscode);

        // MLXCEL_NVFP4_NATIVE_REPACK is retained as a compatibility no-op for
        // the direct route; both CUDA and non-CUDA already default there.
        assert_eq!(route_of(Metal, true, false), DirectTranscode);
        assert_eq!(route_of(Cuda, true, false), DirectTranscode);

        // MLXCEL_NVFP4_DENSE_REPACK forces the dense route on any build. CUDA
        // keeps native NVFP4, while non-CUDA without the native override falls
        // back to affine for explicit rollback/comparison.
        assert_eq!(route_of(Cuda, false, true), DenseNative);
        assert_eq!(route_of(Metal, false, true), DenseAffine);

        // Both overrides forced at once: MLXCEL_NVFP4_DENSE_REPACK wins the
        // top-level route (dense, not direct transcode) on both builds, but
        // the dense route still targets native NVFP4 because
        // MLXCEL_NVFP4_NATIVE_REPACK is also set.
        assert_eq!(route_of(Cuda, true, true), DenseNative);
        assert_eq!(route_of(Metal, true, true), DenseNative);
    }

    /// ROCm runs NVFP4 natively since lablup/mlxcel#2617, so it takes the
    /// same routes as Metal: the direct transcode by default, and the dense
    /// fallback (affine unless `MLXCEL_NVFP4_NATIVE_REPACK` is set) only when
    /// `MLXCEL_NVFP4_DENSE_REPACK` asks for it. Nothing is converted
    /// unconditionally any more (issue #1806 made it `DenseAffine` until then).
    #[test]
    fn nvfp4_repack_strategy_is_native_on_rocm() {
        use mlxcel_core::hardware::GpuBackendKind::{Metal, Rocm};
        for native_forced in [false, true] {
            for dense_forced in [false, true] {
                let route = nvfp4_repack_strategy(Rocm, native_forced, dense_forced).unwrap();
                let metal = nvfp4_repack_strategy(Metal, native_forced, dense_forced).unwrap();
                assert_eq!(
                    route.strategy, metal.strategy,
                    "ROCm (native_forced={native_forced}, dense_forced={dense_forced})"
                );
                assert!(!route.conversion_required);
            }
        }
        assert_eq!(
            nvfp4_repack_strategy(Rocm, false, false).unwrap().strategy,
            Nvfp4RepackStrategy::DirectTranscode
        );
    }

    /// Issue #1806 acceptance: every backend whose table row keeps NVFP4
    /// native chooses exactly the route the pre-#1806 function chose for it,
    /// with the historical skip behavior, and every other backend converts or
    /// refuses. Walks `GpuBackendKind::ALL`, so a new backend kind cannot slip
    /// through a wildcard.
    #[test]
    fn nvfp4_repack_strategy_keeps_pre_1806_routes_where_native() {
        use mlxcel_core::hardware::{GpuBackendKind, QuantMode, QuantModeSupport};
        // The pre-#1806 function, verbatim, with its `cuda_build` input.
        fn pre_1806(
            cuda_build: bool,
            native_forced: bool,
            dense_forced: bool,
        ) -> Nvfp4RepackStrategy {
            if dense_forced {
                if cuda_build || native_forced {
                    Nvfp4RepackStrategy::DenseNative
                } else {
                    Nvfp4RepackStrategy::DenseAffine
                }
            } else {
                Nvfp4RepackStrategy::DirectTranscode
            }
        }
        for backend in GpuBackendKind::ALL {
            for native_forced in [false, true] {
                for dense_forced in [false, true] {
                    let route = nvfp4_repack_strategy(backend, native_forced, dense_forced);
                    match backend.quant_mode_support(QuantMode::Nvfp4) {
                        QuantModeSupport::Native => {
                            let route = route.unwrap();
                            assert_eq!(
                                route.strategy,
                                pre_1806(
                                    backend == GpuBackendKind::Cuda,
                                    native_forced,
                                    dense_forced
                                ),
                                "{backend:?} (native_forced={native_forced}, dense_forced={dense_forced})"
                            );
                            assert!(!route.conversion_required, "{backend:?}");
                        }
                        QuantModeSupport::ConvertTo(QuantMode::Affine) => {
                            let route = route.unwrap();
                            assert_eq!(route.strategy, Nvfp4RepackStrategy::DenseAffine);
                            assert!(route.conversion_required);
                        }
                        _ => {
                            assert!(route.is_err(), "{backend:?} has no NVFP4 route");
                        }
                    }
                }
            }
        }
    }

    /// Issue #1806: where conversion is required, an unconvertible layer is a
    /// load error naming the layer and the reason; elsewhere it stays a skip.
    #[test]
    fn nvfp4_layer_not_repacked_fails_only_when_conversion_is_required() {
        let prefix = "language_model.model.layers.3.mlp.down_proj";
        let required = Nvfp4LoadRoute {
            backend: mlxcel_core::hardware::GpuBackendKind::Rocm,
            strategy: Nvfp4RepackStrategy::DenseAffine,
            reason: String::new(),
            conversion_required: true,
        };
        let err = nvfp4_layer_not_repacked(&required, prefix, "in_dim 24 is odd").unwrap_err();
        assert!(err.contains(prefix), "{err}");
        assert!(err.contains("in_dim 24 is odd"), "{err}");
        assert!(err.contains("affine"), "{err}");
        assert!(
            err.contains("ROCm"),
            "the error names the route's backend: {err}"
        );

        let optional = Nvfp4LoadRoute {
            conversion_required: false,
            ..required
        };
        assert!(nvfp4_layer_not_repacked(&optional, prefix, "in_dim 24 is odd").is_ok());
    }

    /// The conversion route (`DenseAffine`, conversion required) a backend
    /// whose table row says `ConvertTo(Affine)` takes, driven on any host
    /// through `repack_nvfp4_weights_with_route` (issue #1806). No backend
    /// takes it since ROCm gained NVFP4 kernels (lablup/mlxcel#2617), so the
    /// route is built by hand; the conversion stays for the next backend
    /// without a kernel.
    fn conversion_route() -> Nvfp4LoadRoute {
        Nvfp4LoadRoute {
            backend: mlxcel_core::hardware::GpuBackendKind::Rocm,
            strategy: Nvfp4RepackStrategy::DenseAffine,
            reason: "the ROCm backend has no native NVFP4 kernel, so the weights are converted \
                     to affine 4-bit at load"
                .to_string(),
            conversion_required: true,
        }
    }

    /// A ModelOpt triplet `[2, 32]` of 1.0s: nibble 0x2 is E2M1 1.0, block
    /// scales 1.0 as f16, `weight_scale_2` 1.0.
    fn modelopt_triplet(
        prefix: &str,
        scale2: &[f32],
        with_scales: bool,
    ) -> mlxcel_core::weights::WeightMap {
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            format!("{prefix}.weight"),
            mlxcel_core::from_bytes(&[0x22u8; 32], &[2, 16], mlxcel_core::dtype::UINT8),
        );
        if with_scales {
            let one = mlxcel_core::from_slice_f32(&[1.0; 4], &[2, 2]);
            weights.insert(
                format!("{prefix}.weight_scale"),
                mlxcel_core::astype(&one, mlxcel_core::dtype::FLOAT16),
            );
        }
        weights.insert(
            format!("{prefix}.weight_scale_2"),
            mlxcel_core::from_slice_f32(scale2, &[scale2.len() as i32]),
        );
        weights
    }

    #[test]
    fn conversion_route_converts_a_modelopt_triplet_to_affine() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let prefix = "model.layers.0.mlp.up_proj";
        let mut weights = modelopt_triplet(prefix, &[1.0], true);
        repack_nvfp4_weights_with_route(&mut weights, None, &conversion_route()).unwrap();
        assert!(
            weights.contains_key(&format!("{prefix}.biases")),
            "affine zero points"
        );
        assert!(!weights.contains_key(&format!("{prefix}.global_scale")));
        assert!(!weights.contains_key(&format!("{prefix}.weight_scale")));
        assert!(!weights.contains_key(&format!("{prefix}.weight_scale_2")));
        let w = weights.get(&format!("{prefix}.weight")).unwrap();
        assert_eq!(mlxcel_core::array_dtype(w), mlxcel_core::dtype::UINT32);
        // Affine 4-bit at group 32: [2, 32 * 4 / 32] words, one scale per row.
        assert_eq!(mlxcel_core::array_shape(w), vec![2, 4]);
        let scales = weights.get(&format!("{prefix}.scales")).unwrap();
        assert_eq!(mlxcel_core::array_shape(scales), vec![2, 1]);
    }

    #[test]
    fn conversion_route_fails_the_load_for_an_unconvertible_layer() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let prefix = "model.layers.1.mlp.down_proj";
        let mut bad_scale2 = modelopt_triplet(prefix, &[1.0, 1.0], true);
        let err = repack_nvfp4_weights_with_route(&mut bad_scale2, None, &conversion_route())
            .expect_err("a non-scalar weight_scale_2 cannot be converted");
        assert!(
            err.contains(prefix) && err.contains("weight_scale_2"),
            "{err}"
        );

        let mut no_scales = modelopt_triplet(prefix, &[1.0], false);
        let err = repack_nvfp4_weights_with_route(&mut no_scales, None, &conversion_route())
            .expect_err("a packed weight without block scales cannot be converted");
        assert!(
            err.contains(prefix) && err.contains("weight_scale"),
            "{err}"
        );

        let mut wrong_dtype = modelopt_triplet(prefix, &[1.0], true);
        wrong_dtype.insert(
            format!("{prefix}.weight"),
            mlxcel_core::from_slice_f32(&[0.0; 32], &[2, 16]),
        );
        let err = repack_nvfp4_weights_with_route(&mut wrong_dtype, None, &conversion_route())
            .expect_err("a non-U8 weight is not packed FP4");
        assert!(err.contains(prefix) && err.contains("dtype"), "{err}");

        // The same malformed layer on a native route is also rejected before
        // binding; required weight metadata cannot be treated like optional
        // activation calibration.
        let native =
            nvfp4_repack_strategy(mlxcel_core::hardware::GpuBackendKind::Metal, false, false)
                .unwrap();
        let mut skipped = modelopt_triplet(prefix, &[1.0, 1.0], true);
        let error = repack_nvfp4_weights_with_route(&mut skipped, None, &native)
            .expect_err("a malformed tensor scale must fail on a native route too");
        assert!(error.contains("weight_scale_2"), "{error}");
        assert!(!skipped.contains_key(&format!("{prefix}.scales")));
    }

    /// The threaded, per-block reconstruction must equal the historical
    /// per-element serial loop bit for bit, or the dense-affine rollback on
    /// Metal would drift.
    #[test]
    fn threaded_nvfp4_dequant_matches_the_serial_loop_bit_for_bit() {
        let (out_dim, in_dim) = (37usize, 96usize);
        let packed_dim = in_dim / 2;
        let num_groups = in_dim / NVFP4_SOURCE_GROUP_SIZE;
        let weight_bytes: Vec<u8> = (0..out_dim * packed_dim)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8)
            .collect();
        let scale_bytes: Vec<u8> = (0..out_dim * num_groups)
            .flat_map(|i| (0.013f32 * (i % 29) as f32 + 0.25).to_le_bytes())
            .collect();
        let scale2 = 0.731f32;
        let mut serial = Vec::with_capacity(out_dim * in_dim);
        for row in 0..out_dim {
            for col in 0..in_dim {
                let byte = weight_bytes[row * packed_dim + col / 2];
                let nibble = if col % 2 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let s = (row * num_groups + col / NVFP4_SOURCE_GROUP_SIZE) * 4;
                let scale = f32::from_le_bytes([
                    scale_bytes[s],
                    scale_bytes[s + 1],
                    scale_bytes[s + 2],
                    scale_bytes[s + 3],
                ]);
                serial.push(fp4_e2m1_to_f32(nibble) * scale * scale2);
            }
        }
        let threaded =
            dequantize_modelopt_nvfp4_rows(&weight_bytes, &scale_bytes, scale2, out_dim, in_dim);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&threaded), bits(&serial));
    }

    // --- f8_e4m3_to_f32 tests ---

    #[test]
    fn f8_e4m3_positive_zero() {
        // 0b0_0000_000 = 0x00
        assert_eq!(f8_e4m3_to_f32(0x00), 0.0f32);
    }

    #[test]
    fn f8_e4m3_negative_zero() {
        // 0b1_0000_000 = 0x80
        let v = f8_e4m3_to_f32(0x80);
        assert_eq!(v, 0.0f32);
        // Negative zero: sign bit set
        assert!(v.is_sign_negative() || v == 0.0);
    }

    #[test]
    fn f8_e4m3_one() {
        // 1.0 = (-1)^0 * 2^(7-7) * (1 + 0/8) = 2^0 * 1.0 = 1.0
        // exp=7 (0b0111), mant=0 (0b000) => 0b0_0111_000 = 0x38
        assert!((f8_e4m3_to_f32(0x38) - 1.0f32).abs() < 1e-6);
    }

    #[test]
    fn f8_e4m3_negative_one() {
        // -1.0: sign=1, exp=7, mant=0 => 0b1_0111_000 = 0xB8
        assert!((f8_e4m3_to_f32(0xB8) - (-1.0f32)).abs() < 1e-6);
    }

    #[test]
    fn f8_e4m3_max_value() {
        // Max normal: exp=14 (0b1110), mant=7 (0b111), sign=0
        // value = 2^(14-7) * (1 + 7/8) = 128 * 1.875 = 240.0
        // Wait: E4M3FN max is 448. Let me recalculate:
        // max exp for normal = 0b1110 = 14 (0b1111 with mant=0b111 is NaN only if mant != 0)
        // Actually 0b1111 with mant=0 gives 2^(15-7)*(1+0/8) = 256 — but spec says max=448
        // E4M3FN: exp=0b1111=15, mant=0b110=6 => 2^(15-7)*(1+6/8) = 256*1.75 = 448
        // exp=0b1111=15, mant=0b111=7 => NaN (special case for E4M3FN)
        // 0b0_1111_110 = 0x7E
        let v = f8_e4m3_to_f32(0x7E);
        assert!((v - 448.0f32).abs() < 1e-3, "Expected 448.0, got {v}");
    }

    #[test]
    fn f8_e4m3_subnormal() {
        // Subnormal: exp=0, mant=1 => value = 1 * 2^(-9) = 1/512
        // 0b0_0000_001 = 0x01
        let expected = 1.0f32 / 512.0;
        let v = f8_e4m3_to_f32(0x01);
        assert!((v - expected).abs() < 1e-8, "Expected {expected}, got {v}");
    }

    #[test]
    fn f8_e4m3_nan() {
        // NaN: exp=0b1111=15, mant non-zero — 0b0_1111_111 = 0x7F
        assert!(f8_e4m3_to_f32(0x7F).is_nan());
        // Also negative NaN: 0b1_1111_111 = 0xFF
        assert!(f8_e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn f8_e4m3_two() {
        // 2.0: exp=8 (0b1000), mant=0 => 2^(8-7)*(1+0) = 2.0
        // 0b0_1000_000 = 0x40
        assert!((f8_e4m3_to_f32(0x40) - 2.0f32).abs() < 1e-6);
    }

    // --- f8_e5m2_to_f32 tests ---

    #[test]
    fn f8_e5m2_positive_zero() {
        // 0b0_00000_00 = 0x00
        assert_eq!(f8_e5m2_to_f32(0x00), 0.0f32);
    }

    #[test]
    fn f8_e5m2_negative_zero() {
        // 0b1_00000_00 = 0x80
        let v = f8_e5m2_to_f32(0x80);
        assert_eq!(v, 0.0f32);
    }

    #[test]
    fn f8_e5m2_one() {
        // 1.0: exp=15 (bias=15 => 2^0=1), mant=0
        // 0b0_01111_00 = 0x3C
        assert!((f8_e5m2_to_f32(0x3C) - 1.0f32).abs() < 1e-6);
    }

    #[test]
    fn f8_e5m2_negative_one() {
        // -1.0: sign=1, exp=15, mant=0 => 0b1_01111_00 = 0xBC
        assert!((f8_e5m2_to_f32(0xBC) - (-1.0f32)).abs() < 1e-6);
    }

    #[test]
    fn f8_e5m2_positive_infinity() {
        // +inf: exp=0b11111=31, mant=0, sign=0 => 0b0_11111_00 = 0x7C
        assert!(f8_e5m2_to_f32(0x7C).is_infinite());
        assert!(f8_e5m2_to_f32(0x7C).is_sign_positive());
    }

    #[test]
    fn f8_e5m2_negative_infinity() {
        // -inf: sign=1, exp=31, mant=0 => 0b1_11111_00 = 0xFC
        assert!(f8_e5m2_to_f32(0xFC).is_infinite());
        assert!(f8_e5m2_to_f32(0xFC).is_sign_negative());
    }

    #[test]
    fn f8_e5m2_nan() {
        // NaN: exp=31, mant non-zero => 0b0_11111_01 = 0x7D
        assert!(f8_e5m2_to_f32(0x7D).is_nan());
        // 0b0_11111_10 = 0x7E
        assert!(f8_e5m2_to_f32(0x7E).is_nan());
        // 0b0_11111_11 = 0x7F
        assert!(f8_e5m2_to_f32(0x7F).is_nan());
    }

    #[test]
    fn f8_e5m2_subnormal() {
        // Subnormal: exp=0, mant=1, sign=0 => value = 1 * 2^(-16)
        // 0b0_00000_01 = 0x01
        let expected = 1.0f32 / 65536.0;
        let v = f8_e5m2_to_f32(0x01);
        assert!((v - expected).abs() < 1e-10, "Expected {expected}, got {v}");
    }

    #[test]
    fn f8_e5m2_two() {
        // 2.0: exp=16 (2^(16-15)=2), mant=0 => 0b0_10000_00 = 0x40
        assert!((f8_e5m2_to_f32(0x40) - 2.0f32).abs() < 1e-6);
    }

    #[test]
    fn f8_e5m2_1_25() {
        // 1.25: exp=15, mant=1 => 2^0 * (1 + 1/4) = 1.25
        // 0b0_01111_01 = 0x3D
        assert!((f8_e5m2_to_f32(0x3D) - 1.25f32).abs() < 1e-6);
    }

    // --- fp4_e2m1_to_f32 tests (all 16 nibble values) ---

    #[test]
    fn fp4_e2m1_all_positive_values() {
        // FP4 E2M1: sign|exp[1:0]|mant
        // Positive: sign=0
        // 0b0_00_0 = 0x0 → 0.0 (subnormal, mant=0)
        assert_eq!(fp4_e2m1_to_f32(0x0), 0.0f32);
        // 0b0_00_1 = 0x1 → 0.5 (subnormal, mant=1)
        assert!((fp4_e2m1_to_f32(0x1) - 0.5f32).abs() < 1e-6);
        // 0b0_01_0 = 0x2 → 2^0 * 1.0 = 1.0
        assert!((fp4_e2m1_to_f32(0x2) - 1.0f32).abs() < 1e-6);
        // 0b0_01_1 = 0x3 → 2^0 * 1.5 = 1.5
        assert!((fp4_e2m1_to_f32(0x3) - 1.5f32).abs() < 1e-6);
        // 0b0_10_0 = 0x4 → 2^1 * 1.0 = 2.0
        assert!((fp4_e2m1_to_f32(0x4) - 2.0f32).abs() < 1e-6);
        // 0b0_10_1 = 0x5 → 2^1 * 1.5 = 3.0
        assert!((fp4_e2m1_to_f32(0x5) - 3.0f32).abs() < 1e-6);
        // 0b0_11_0 = 0x6 → 2^2 * 1.0 = 4.0
        assert!((fp4_e2m1_to_f32(0x6) - 4.0f32).abs() < 1e-6);
        // 0b0_11_1 = 0x7 → 2^2 * 1.5 = 6.0
        assert!((fp4_e2m1_to_f32(0x7) - 6.0f32).abs() < 1e-6);
    }

    #[test]
    fn fp4_e2m1_all_negative_values() {
        // Negative: sign=1 (bit 3 set)
        // 0b1_00_0 = 0x8 → -0.0
        assert_eq!(fp4_e2m1_to_f32(0x8), -0.0f32);
        // 0b1_00_1 = 0x9 → -0.5
        assert!((fp4_e2m1_to_f32(0x9) - (-0.5f32)).abs() < 1e-6);
        // 0b1_01_0 = 0xA → -1.0
        assert!((fp4_e2m1_to_f32(0xA) - (-1.0f32)).abs() < 1e-6);
        // 0b1_01_1 = 0xB → -1.5
        assert!((fp4_e2m1_to_f32(0xB) - (-1.5f32)).abs() < 1e-6);
        // 0b1_10_0 = 0xC → -2.0
        assert!((fp4_e2m1_to_f32(0xC) - (-2.0f32)).abs() < 1e-6);
        // 0b1_10_1 = 0xD → -3.0
        assert!((fp4_e2m1_to_f32(0xD) - (-3.0f32)).abs() < 1e-6);
        // 0b1_11_0 = 0xE → -4.0
        assert!((fp4_e2m1_to_f32(0xE) - (-4.0f32)).abs() < 1e-6);
        // 0b1_11_1 = 0xF → -6.0
        assert!((fp4_e2m1_to_f32(0xF) - (-6.0f32)).abs() < 1e-6);
    }

    // --- f32_to_f8_e4m3 tests (issue #693 direct NVFP4 transcode) ---

    #[test]
    fn f32_to_f8_e4m3_roundtrips_every_e4m3_value() {
        // E4M3 is a subset of f32, so decode-then-encode must recover the exact
        // byte for every representable value. This is what makes the direct
        // NVFP4 transcode bit-exact: the load-time F8_E4M3 -> f16 block-scale
        // decode is reversed losslessly to hand MLX the checkpoint's own scales.
        for byte in 0u8..=255 {
            let v = f8_e4m3_to_f32(byte);
            if v.is_nan() {
                continue; // 0x7F / 0xFF NaN encodings
            }
            let enc = f32_to_f8_e4m3(v);
            if v == 0.0 {
                // +0 (0x00) and -0 (0x80) both decode to a signed zero.
                assert_eq!(enc & 0x7F, 0, "byte {byte:#04x} zero magnitude");
                assert_eq!(enc & 0x80, byte & 0x80, "byte {byte:#04x} zero sign");
            } else {
                assert_eq!(
                    enc, byte,
                    "byte {byte:#04x} decoded {v} re-encoded to {enc:#04x}"
                );
            }
        }
    }

    #[test]
    fn f32_to_f8_e4m3_handles_specials_and_rounding() {
        assert_eq!(f32_to_f8_e4m3(f32::NAN), 0x7F);
        assert_eq!(f32_to_f8_e4m3(0.0), 0x00);
        assert_eq!(f32_to_f8_e4m3(-0.0), 0x80);
        assert_eq!(f32_to_f8_e4m3(448.0), 0x7E); // largest finite magnitude
        assert_eq!(f32_to_f8_e4m3(1000.0), 0x7E); // saturates (no infinity)
        assert_eq!(f32_to_f8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_f8_e4m3(f32::INFINITY), 0x7E);
        // Round-to-nearest-even: 1.0 -> 0x38, 1.125 -> 0x39, midpoint 1.0625
        // ties to even (0x38).
        assert_eq!(f32_to_f8_e4m3(1.0), 0x38);
        assert_eq!(f32_to_f8_e4m3(1.125), 0x39);
        assert_eq!(f32_to_f8_e4m3(1.0625), 0x38);
    }

    /// Fixture for issue #693: the direct ModelOpt NVFP4 transcode reproduces
    /// the checkpoint's dequantized values bit-exactly, while the dense f16 ->
    /// MLX `quantize(mode="nvfp4")` fallback drifts by at most one FP8
    /// block-scale plus one FP4 rounding step. Documents that tolerance.
    #[test]
    fn nvfp4_direct_transcode_is_exact_and_bounds_dense_drift() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let out_dim = 2usize;
        let in_dim = 16usize; // one group_size=16 block per row
        let packed_dim = in_dim / 2; // 8 U8 bytes per row

        // Column c uses E2M1 nibble (c % 16) so the block exercises the whole
        // LUT (including the +-6 extremes and the zeros). Two nibbles per byte,
        // low nibble first, matching the ModelOpt packing.
        let nibbles: Vec<u8> = (0..in_dim).map(|c| (c % 16) as u8).collect();
        let mut weight_bytes = Vec::with_capacity(out_dim * packed_dim);
        for _ in 0..out_dim {
            for b in 0..packed_dim {
                let low = nibbles[2 * b] & 0xF;
                let high = nibbles[2 * b + 1] & 0xF;
                weight_bytes.push((high << 4) | low);
            }
        }

        // Distinct mid-range E4M3 block scale per row and one global scale.
        let scale_row_bytes: [u8; 2] = [0x40, 0x3A]; // decode to 2.0 and 1.25
        let scale2 = 0.5f32;

        // Reference: fp4 * e4m3_decode(scale) * weight_scale_2.
        let mut reference = vec![0f32; out_dim * in_dim];
        for r in 0..out_dim {
            let s = f8_e4m3_to_f32(scale_row_bytes[r]);
            for c in 0..in_dim {
                reference[r * in_dim + c] = fp4_e2m1_to_f32(nibbles[c]) * s * scale2;
            }
        }

        // DIRECT: reinterpret U8 -> U32, re-encode block scales to E4M3 U8,
        // native NVFP4 dequantize, then apply the global scalar in Rust (this
        // mirrors QuantizedWeight::apply_global_scale).
        let weight_u32 = mlxcel_core::from_bytes(
            &weight_bytes,
            &[out_dim as i32, (packed_dim / 4) as i32],
            mlxcel_core::dtype::UINT32,
        );
        let mut e4m3 = Vec::with_capacity(out_dim);
        for &scale_byte in scale_row_bytes.iter().take(out_dim) {
            e4m3.push(f32_to_f8_e4m3(f8_e4m3_to_f32(scale_byte)));
        }
        let scales_u8 =
            mlxcel_core::from_bytes(&e4m3, &[out_dim as i32, 1i32], mlxcel_core::dtype::UINT8);
        let direct_deq = unsafe {
            mlxcel_core::dequantize(&weight_u32, &scales_u8, std::ptr::null(), 16, 4, "nvfp4")
        };
        let direct_deq_f32 = mlxcel_core::astype(&direct_deq, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&direct_deq_f32);
        let direct: Vec<f32> = mlxcel_core::array_to_raw_bytes(&direct_deq_f32)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * scale2)
            .collect();

        let direct_err = direct
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            direct_err < 1e-4,
            "direct transcode must be bit-exact to the checkpoint, max err {direct_err}"
        );

        // DENSE fallback: fp4*scale*scale2 -> f16 -> MLX quantize(nvfp4) -> dequant.
        let dense_f16 = mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&reference, &[out_dim as i32, in_dim as i32]),
            mlxcel_core::dtype::FLOAT16,
        );
        let quant = mlxcel_core::quantize_weights_with_mode(&dense_f16, 16, 4, "nvfp4");
        let dense_w = mlxcel_core::quantized_weights_w(&quant);
        let dense_s = mlxcel_core::quantized_weights_scales(&quant);
        let dense_deq = unsafe {
            mlxcel_core::dequantize(
                dense_w.as_ref().unwrap(),
                dense_s.as_ref().unwrap(),
                std::ptr::null(),
                16,
                4,
                "nvfp4",
            )
        };
        let dense_deq_f32 = mlxcel_core::astype(&dense_deq, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&dense_deq_f32);
        let dense: Vec<f32> = mlxcel_core::array_to_raw_bytes(&dense_deq_f32)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Direct vs dense drift is bounded by the dense path's re-quantization
        // (one E4M3 block-scale rounding plus one FP4 step). The block amax is
        // 6 * 2.0 * 0.5 = 6.0, giving an FP4 half-step bound near 1.0; assert a
        // generous multiple and keep the direct path as the exact reference.
        let max_ref = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let dense_drift = direct
            .iter()
            .zip(&dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            dense_drift <= 0.5 * max_ref + 1e-3,
            "dense drift {dense_drift} exceeded the FP8/FP4 requant bound {}",
            0.5 * max_ref
        );
    }

    // --- f16_to_f32 tests ---

    #[test]
    fn f16_to_f32_positive_zero() {
        // +0.0: 0x0000
        assert_eq!(f16_to_f32(0x0000), 0.0f32);
    }

    #[test]
    fn f16_to_f32_negative_zero() {
        // -0.0: 0x8000
        let v = f16_to_f32(0x8000);
        assert!(v == 0.0f32 && v.is_sign_negative());
    }

    #[test]
    fn f16_to_f32_one() {
        // 1.0: sign=0, exp=15 (0b01111), mant=0 → 0x3C00
        assert!((f16_to_f32(0x3C00) - 1.0f32).abs() < 1e-6);
    }

    #[test]
    fn f16_to_f32_negative_one() {
        // -1.0: sign=1, exp=15, mant=0 → 0xBC00
        assert!((f16_to_f32(0xBC00) - (-1.0f32)).abs() < 1e-6);
    }

    #[test]
    fn f16_to_f32_positive_infinity() {
        // +inf: exp=0x1F, mant=0, sign=0 → 0x7C00
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7C00).is_sign_positive());
    }

    #[test]
    fn f16_to_f32_nan() {
        // NaN: exp=0x1F, mant≠0 → e.g. 0x7E00
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn f16_to_f32_subnormal() {
        // Smallest positive subnormal f16: exp=0, mant=1 → 0x0001
        // value = 2^(-14) * (1/1024) ≈ 5.96e-8
        let v = f16_to_f32(0x0001);
        let expected = 2.0f32.powi(-24);
        assert!((v - expected).abs() < 1e-10, "Expected {expected}, got {v}");
    }

    #[test]
    fn f16_to_f32_two() {
        // 2.0: exp=16, mant=0 → 0x4000
        assert!((f16_to_f32(0x4000) - 2.0f32).abs() < 1e-6);
    }

    // --- normalize_nvfp4_keys tests ---

    #[test]
    fn config_has_quantization_metadata_sees_nested_compressed_tensors_config() {
        // Kimi K3 (issue #1334): no MLX `quantization` block anywhere, and the
        // only declaration is the compressed-tensors `quantization_config`
        // nested under `text_config`. That must count as quantized so the
        // Apple Silicon bf16 -> f16 conversion is skipped and the model
        // stays uniformly bf16 around its uint8 / uint32 mxfp4 experts.
        let kimi_k3 = serde_json::json!({
            "model_type": "kimi_k3",
            "text_config": {
                "model_type": "kimi_linear",
                "quantization_config": {
                    "format": "mxfp4-pack-quantized",
                    "quant_method": "compressed-tensors"
                }
            },
            "vision_config": {}
        });
        assert!(config_has_quantization_metadata(&kimi_k3));

        // The same shape with nothing declared converts as usual.
        let dense = serde_json::json!({
            "model_type": "kimi_k3",
            "text_config": { "model_type": "kimi_linear" },
            "vision_config": {}
        });
        assert!(!config_has_quantization_metadata(&dense));

        // And the MLX spelling at either level still counts.
        assert!(config_has_quantization_metadata(&serde_json::json!({
            "quantization": { "group_size": 64, "bits": 4 }
        })));
        assert!(config_has_quantization_metadata(&serde_json::json!({
            "text_config": { "quantization": { "group_size": 64, "bits": 4 } }
        })));

        // A `null` declares nothing, at either level.
        assert!(!config_has_quantization_metadata(&serde_json::json!({
            "quantization": null,
            "text_config": { "quantization_config": null }
        })));
    }

    #[test]
    fn gemma3n_bf16_key_keeps_every_tensor_not_just_the_language_mlp() {
        // The attention and vision entries are the point: under the old policy
        // they converted to f16 and met the kept bf16 MLP, and MLX promotes
        // that pair to f32.
        assert!(gemma3n_bf16_key(
            "model.language_model.layers.0.mlp.gate_proj.weight"
        ));
        assert!(gemma3n_bf16_key(
            "model.language_model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(gemma3n_bf16_key(
            "model.vision_tower.timm_model.conv_stem.conv.weight"
        ));
        assert!(gemma3n_bf16_key("model.embed_vision.embedding.weight"));
    }

    fn modelopt_nvfp4_declaration() -> Value {
        serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "config_groups": { "group_0": { "weights": {
                "num_bits": 4, "type": "float", "group_size": 16
            } } }
        })
    }

    fn compressed_tensors_nvfp4_declaration() -> Value {
        serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": { "group_0": { "weights": {
                "num_bits": 4, "type": "float", "group_size": 16
            } } }
        })
    }

    /// An NVFP4 export has no MLX `quantization` block, so a family that only
    /// reads that block loaded every repacked linear from its shapes, with a
    /// warning each. The text config now gets the repacked layout, wherever
    /// the export declares its format.
    #[test]
    fn an_nvfp4_declaration_gives_the_text_config_the_repacked_layout() {
        let layout = serde_json::json!({ "group_size": 16, "bits": 4 });
        let dir = std::env::temp_dir().join(format!(
            "mlxcel_merge_nvfp4_{}_{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for declaration in [
            modelopt_nvfp4_declaration(),
            compressed_tensors_nvfp4_declaration(),
        ] {
            // Declared at the top level, as a VLM wrapper and a text-only
            // checkpoint both do, with and without a model directory.
            let full = serde_json::json!({
                "model_type": "qwen3_5",
                "quantization_config": declaration,
                "text_config": { "hidden_size": 64 }
            });
            for model_dir in [Some(dir.as_path()), None] {
                let mut text_config = full["text_config"].clone();
                assert!(
                    merge_modelopt_nvfp4_quantization(&mut text_config, &full, model_dir).unwrap()
                );
                assert_eq!(text_config["quantization"], layout);
                assert_eq!(text_config["hidden_size"], 64);
            }
            // Declared inside `text_config`.
            let nested = serde_json::json!({
                "text_config": { "quantization_config": full["quantization_config"] }
            });
            for model_dir in [Some(dir.as_path()), None] {
                let mut text_config = nested["text_config"].clone();
                assert!(
                    merge_modelopt_nvfp4_quantization(&mut text_config, &nested, model_dir)
                        .unwrap()
                );
                assert_eq!(text_config["quantization"], layout);
            }
        }

        // ModelOpt's sidecar file declares it too, for a caller that has the
        // directory; one that has only the parsed config cannot see it.
        std::fs::write(
            dir.join("hf_quant_config.json"),
            r#"{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}}"#,
        )
        .unwrap();
        let bare = serde_json::json!({ "model_type": "qwen3_5" });
        let mut text_config = bare.clone();
        assert!(merge_modelopt_nvfp4_quantization(&mut text_config, &bare, Some(&dir)).unwrap());
        assert_eq!(text_config["quantization"], layout);
        let mut text_config = bare.clone();
        assert!(!merge_modelopt_nvfp4_quantization(&mut text_config, &bare, None).unwrap());
        assert!(text_config.get("quantization").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A declared `quantization` block always wins, and a checkpoint that
    /// declares no NVFP4 is left alone.
    #[test]
    fn the_nvfp4_layout_is_merged_only_where_it_applies() {
        let dir = std::env::temp_dir().join(format!(
            "mlxcel_merge_nvfp4_{}_{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let declared = serde_json::json!({ "group_size": 64, "bits": 8 });
        let full = serde_json::json!({ "quantization_config": modelopt_nvfp4_declaration() });
        let mut text_config = serde_json::json!({ "quantization": declared });
        assert!(!merge_modelopt_nvfp4_quantization(&mut text_config, &full, Some(&dir)).unwrap());
        assert_eq!(text_config["quantization"], declared);

        for quantization_config in [
            None,
            Some(serde_json::json!({ "quant_method": "modelopt", "quant_algo": "FP8" })),
            Some(
                serde_json::json!({ "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION" }),
            ),
            Some(serde_json::json!({
                "quant_method": "compressed-tensors", "format": "float-quantized"
            })),
            Some(serde_json::json!({ "quant_method": "fp8", "weight_block_size": [128, 128] })),
        ] {
            let mut full = serde_json::json!({ "model_type": "qwen3_5" });
            if let Some(quantization_config) = quantization_config.clone() {
                full["quantization_config"] = quantization_config;
            }
            for model_dir in [Some(dir.as_path()), None] {
                let mut text_config = serde_json::json!({ "hidden_size": 64 });
                assert!(
                    !merge_modelopt_nvfp4_quantization(&mut text_config, &full, model_dir).unwrap(),
                    "{quantization_config:?}"
                );
                assert_eq!(text_config, serde_json::json!({ "hidden_size": 64 }));
            }
        }

        // A text config that is not an object cannot take the block.
        let mut not_an_object = serde_json::json!("qwen3_5");
        let error = merge_modelopt_nvfp4_quantization(&mut not_an_object, &full, None).unwrap_err();
        assert!(error.contains("non-object"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// llm-compressor writes a Gemma 4 MoE layer's experts as one linear each
    /// (`RedHatAI/gemma-4-26B-A4B-it-NVFP4`), and the model loads them stacked
    /// under `experts.switch_glu`. Every layer's experts are stacked there,
    /// each expert's NVFP4 tensor scale with them, and nothing else moves.
    #[test]
    fn gemma4_per_expert_planes_are_stacked_under_switch_glu() {
        use crate::models::switch_layers::{
            SwitchLinear, expect_native_nvfp4_load, insert_modelopt_expert_plane,
            stacked_inv_global_scale,
        };

        let mut weights = mlxcel_core::weights::WeightMap::new();
        for layer in 0..2usize {
            for e in 0..3usize {
                for (j, (proj, out, input)) in [
                    ("gate_proj", 32, 64),
                    ("up_proj", 32, 64),
                    ("down_proj", 64, 32),
                ]
                .into_iter()
                .enumerate()
                {
                    insert_modelopt_expert_plane(
                        &mut weights,
                        &format!("language_model.model.layers.{layer}.experts.{e}.{proj}"),
                        out,
                        input,
                        (1 + layer * 9 + e * 3 + j) as f32 * 0.25,
                        (layer * 9 + e * 3 + j) as u32,
                    );
                }
            }
        }
        // A dense MLP of the same layer and the router are not experts.
        for key in [
            "language_model.model.layers.0.mlp.gate_proj.weight",
            "language_model.model.layers.0.router.proj.weight",
        ] {
            weights.insert(
                key.to_string(),
                mlxcel_core::from_slice_f32(&[1.0; 4], &[2, 2]),
            );
        }

        crate::models::switch_layers::with_stack_cache(&mut weights, |w, m| {
            stack_gemma4_per_expert_planes(w, None, m)
        })
        .unwrap();

        for layer in 0..2usize {
            let glu = format!("language_model.model.layers.{layer}.experts.switch_glu");
            for (j, proj) in ["gate_proj", "up_proj", "down_proj"]
                .into_iter()
                .enumerate()
            {
                let want: Vec<f32> = (0..3)
                    .map(|e| (1 + layer * 9 + e * 3 + j) as f32 * 0.25)
                    .collect();
                let prefix = format!("{glu}.{proj}");
                assert_eq!(
                    stacked_inv_global_scale(&weights, &prefix),
                    want,
                    "{prefix}"
                );
                expect_native_nvfp4_load(
                    SwitchLinear::from_weights(&weights, &prefix, 16, 4),
                    &prefix,
                    "the stacked Gemma 4 expert plane loads with its multiplier",
                );
            }
        }
        assert!(
            !weights
                .keys()
                .any(|k| k.contains(".experts.0.") || k.contains(".experts.2.")),
            "no per-expert key is left behind"
        );
        // 2 layers x 3 projections x (weight, scales, inv_global_scale) + 2.
        assert_eq!(weights.len(), 20);
        assert!(weights.contains_key("language_model.model.layers.0.mlp.gate_proj.weight"));
        assert!(weights.contains_key("language_model.model.layers.0.router.proj.weight"));

        // A checkpoint whose experts are already stacked is left as it is.
        let before: Vec<String> = {
            let mut keys: Vec<String> = weights.keys().cloned().collect();
            keys.sort();
            keys
        };
        crate::models::switch_layers::with_stack_cache(&mut weights, |w, m| {
            stack_gemma4_per_expert_planes(w, None, m)
        })
        .unwrap();
        let mut after: Vec<String> = weights.keys().cloned().collect();
        after.sort();
        assert_eq!(before, after);
    }

    #[test]
    fn normalize_nvfp4_keys_remaps_language_model_prefix() {
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "model.language_model.layers.0.mlp.gate_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            mlxcel_core::from_slice_f32(&[2.0f32], &[1]),
        );
        normalize_nvfp4_keys(&mut weights);
        assert!(
            weights.contains_key("language_model.model.layers.0.mlp.gate_proj.weight"),
            "Expected remapped key not found"
        );
        assert!(
            weights.contains_key("language_model.model.embed_tokens.weight"),
            "Expected remapped embed_tokens key not found"
        );
        assert!(
            !weights.contains_key("model.language_model.layers.0.mlp.gate_proj.weight"),
            "Old key should be removed"
        );
    }

    #[test]
    fn normalize_nvfp4_keys_remaps_embed_vision_and_lm_head() {
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "model.language_model.norm.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.embed_vision.proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.lm_head.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        normalize_nvfp4_keys(&mut weights);
        assert!(weights.contains_key("embed_vision.proj.weight"));
        assert!(weights.contains_key("lm_head.weight"));
        assert!(!weights.contains_key("model.embed_vision.proj.weight"));
        assert!(!weights.contains_key("model.lm_head.weight"));
    }

    #[test]
    fn normalize_nvfp4_keys_remaps_vision_tower_and_embed_vision() {
        // Representative ModelOpt NVFP4 multimodal key set (issue #749): the
        // vision front-end nests under `model.vision_tower.` / `model.embed_vision.`
        // with the extra `.linear.weight` projection nesting and the bare
        // `std_bias` / `position_embedding_table` tensors. All of them must be
        // stripped to the unprefixed MLX-community convention so the gemma4
        // vision tower and multimodal embedder bind.
        let mut weights = mlxcel_core::weights::WeightMap::new();
        // A `model.language_model.` key is present in every real NVFP4 export
        // and is what arms the remapper.
        weights.insert(
            "model.language_model.layers.0.mlp.gate_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.embed_vision.embedding_projection.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.vision_tower.std_bias".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.vision_tower.patch_embedder.position_embedding_table".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );

        normalize_nvfp4_keys(&mut weights);

        // Vision keys stripped to the unprefixed convention.
        assert!(weights.contains_key("vision_tower.encoder.layers.0.mlp.down_proj.linear.weight"));
        assert!(weights.contains_key("embed_vision.embedding_projection.weight"));
        assert!(weights.contains_key("vision_tower.std_bias"));
        assert!(weights.contains_key("vision_tower.patch_embedder.position_embedding_table"));
        // Text decoder key still remapped (language-model-under-model inversion).
        assert!(weights.contains_key("language_model.model.layers.0.mlp.gate_proj.weight"));
        // No `model.`-prefixed vision key survives.
        assert!(
            !weights
                .keys()
                .any(|k| k.starts_with("model.vision_tower.")
                    || k.starts_with("model.embed_vision.")),
            "prefixed vision keys must be removed; keys: {:?}",
            weights.keys().collect::<Vec<_>>()
        );
    }

    #[test]
    fn normalize_nvfp4_keys_noop_when_no_nvfp4_keys() {
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "language_model.model.layers.0.mlp.gate_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        normalize_nvfp4_keys(&mut weights);
        // The existing key should remain unchanged.
        assert!(weights.contains_key("language_model.model.layers.0.mlp.gate_proj.weight"));
    }

    // --- adopt_gemma4_language_model_prefix tests ---

    fn weights_named(names: &[&str]) -> mlxcel_core::weights::WeightMap {
        names
            .iter()
            .map(|name| {
                (
                    (*name).to_string(),
                    mlxcel_core::from_slice_f32(&[1.0], &[1]),
                )
            })
            .collect()
    }

    fn sorted_names(weights: &mlxcel_core::weights::WeightMap) -> Vec<&str> {
        let mut names: Vec<&str> = weights.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn a_text_only_gemma4_export_moves_under_the_language_model_prefix() {
        // The layout of `mlx-community/Gemma4-E2B-IT-Text-int4`, which used to
        // stop at "Weight not found: language_model.model.embed_tokens.weight".
        let mut weights = weights_named(&[
            "model.embed_tokens.weight",
            "model.embed_tokens.scales",
            "model.embed_tokens_per_layer.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]);
        adopt_gemma4_language_model_prefix(&mut weights);
        assert_eq!(
            sorted_names(&weights),
            [
                "language_model.lm_head.weight",
                "language_model.model.embed_tokens.scales",
                "language_model.model.embed_tokens.weight",
                "language_model.model.embed_tokens_per_layer.weight",
                "language_model.model.layers.0.self_attn.q_proj.weight",
                "language_model.model.norm.weight",
            ]
        );
    }

    #[test]
    fn a_gemma4_checkpoint_in_another_layout_keeps_its_names() {
        // The multimodal layout, with or without stray top-level tensors.
        let multimodal = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "model.embed_tokens.weight",
        ];
        let mut weights = weights_named(&multimodal);
        adopt_gemma4_language_model_prefix(&mut weights);
        let mut expected = multimodal;
        expected.sort_unstable();
        assert_eq!(sorted_names(&weights), expected);

        // `model.` tensors without the text-only embedding table are not that
        // layout, and nothing is guessed about them.
        let other = [
            "model.language_model.embed_tokens.weight",
            "model.vision_tower.weight",
        ];
        let mut weights = weights_named(&other);
        adopt_gemma4_language_model_prefix(&mut weights);
        assert_eq!(sorted_names(&weights), other);
    }

    // --- strip_gemma4_kv_shared_weights tests ---

    fn make_gemma4_text_config(num_hidden_layers: u64, num_kv_shared_layers: u64) -> Value {
        serde_json::json!({
            "text_config": {
                "num_hidden_layers": num_hidden_layers,
                "num_kv_shared_layers": num_kv_shared_layers
            }
        })
    }

    #[test]
    fn strip_gemma4_kv_shared_removes_kv_proj_for_shared_layers() {
        // 4 total layers, 2 kv-shared => first_kv_shared = 2.
        // Layers 2 and 3 are KV-shared and should have k_proj/v_proj/k_norm stripped.
        let config = make_gemma4_text_config(4, 2);
        let mut weights = mlxcel_core::weights::WeightMap::new();
        // Non-shared layer — must stay.
        weights.insert(
            "language_model.model.layers.1.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // KV-shared layer k_proj — must be stripped.
        weights.insert(
            "language_model.model.layers.2.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // KV-shared layer v_proj — must be stripped.
        weights.insert(
            "language_model.model.layers.3.self_attn.v_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // KV-shared layer k_norm — must be stripped.
        weights.insert(
            "language_model.model.layers.2.self_attn.k_norm.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        strip_gemma4_kv_shared_weights(&mut weights, &config);
        assert!(
            weights.contains_key("language_model.model.layers.1.self_attn.k_proj.weight"),
            "Non-shared layer k_proj must not be stripped"
        );
        assert!(
            !weights.contains_key("language_model.model.layers.2.self_attn.k_proj.weight"),
            "KV-shared layer k_proj must be stripped"
        );
        assert!(
            !weights.contains_key("language_model.model.layers.3.self_attn.v_proj.weight"),
            "KV-shared layer v_proj must be stripped"
        );
        assert!(
            !weights.contains_key("language_model.model.layers.2.self_attn.k_norm.weight"),
            "KV-shared layer k_norm must be stripped"
        );
    }

    #[test]
    fn strip_gemma4_kv_shared_does_not_strip_vision_tower_layers() {
        // Vision tower has its own layer numbering that may overlap with the
        // first_kv_shared index.  Those must not be stripped.
        let config = make_gemma4_text_config(35, 20); // first_kv_shared = 15
        let mut weights = mlxcel_core::weights::WeightMap::new();
        // Vision tower layer 15 — overlaps first_kv_shared but must stay.
        weights.insert(
            "vision_tower.encoder.layers.15.self_attn.k_proj.linear.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // LM layer 15 — must be stripped.
        weights.insert(
            "language_model.model.layers.15.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        strip_gemma4_kv_shared_weights(&mut weights, &config);
        assert!(
            weights.contains_key("vision_tower.encoder.layers.15.self_attn.k_proj.linear.weight"),
            "Vision tower k_proj must not be stripped"
        );
        assert!(
            !weights.contains_key("language_model.model.layers.15.self_attn.k_proj.weight"),
            "LM KV-shared layer k_proj must be stripped"
        );
    }

    #[test]
    fn strip_gemma4_kv_shared_noop_when_num_kv_shared_layers_is_zero() {
        let config = make_gemma4_text_config(35, 0);
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "language_model.model.layers.30.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        strip_gemma4_kv_shared_weights(&mut weights, &config);
        assert!(
            weights.contains_key("language_model.model.layers.30.self_attn.k_proj.weight"),
            "No stripping should occur when num_kv_shared_layers is 0"
        );
    }

    #[test]
    fn strip_gemma4_kv_shared_handles_top_level_text_config() {
        // Text-only configs may have num_hidden_layers / num_kv_shared_layers
        // directly at the top level, without a text_config sub-object.
        let config = serde_json::json!({
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2
        });
        let mut weights = mlxcel_core::weights::WeightMap::new();
        weights.insert(
            "model.layers.2.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.layers.1.self_attn.k_proj.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        strip_gemma4_kv_shared_weights(&mut weights, &config);
        assert!(
            !weights.contains_key("model.layers.2.self_attn.k_proj.weight"),
            "KV-shared layer k_proj at model.layers prefix must be stripped"
        );
        assert!(
            weights.contains_key("model.layers.1.self_attn.k_proj.weight"),
            "Non-shared layer must not be stripped"
        );
    }

    /// Issue #636 / security-review follow-up (c1d1c33): the f16-fragile guard
    /// must catch known-fragile `model_type`s, a top-level softcap/logit_scale
    /// key, and the same softcap key nested under `text_config` (the
    /// multimodal-checkpoint blind spot the review flagged), while leaving a
    /// plain healthy family unaffected.
    #[test]
    fn is_f16_fragile_family_covers_model_type_and_softcap_cases() {
        let cases: &[(Value, bool, &str)] = &[
            (
                serde_json::json!({ "model_type": "gemma2" }),
                true,
                "gemma model_type is on the known-fragile substring list",
            ),
            (
                serde_json::json!({
                    "model_type": "llama",
                    "final_logit_softcapping": 30.0
                }),
                true,
                "top-level softcap key implies wide dynamic range",
            ),
            (
                serde_json::json!({
                    "model_type": "llama",
                    "text_config": {
                        "final_logit_softcapping": 30.0
                    }
                }),
                true,
                "softcap nested under text_config must not slip past the guard",
            ),
            (
                serde_json::json!({ "model_type": "llama" }),
                false,
                "plain llama with no softcap/logit_scale is not fragile",
            ),
        ];

        for (config, expected, label) in cases {
            assert_eq!(
                is_f16_fragile_family(config),
                *expected,
                "{label}: {config:?}"
            );
        }
    }

    #[test]
    fn strip_gemma4_kv_shared_works_on_quantized_suffixes() {
        // Quantized checkpoints store k_proj/v_proj/k_norm as three separate
        // tensors with `.linear.weight`, `.linear.scales`, and `.linear.biases`
        // suffixes.  The substring match in strip_gemma4_kv_shared_weights must
        // still remove all three because it checks for the KV_PROJ_SUFFIXES
        // substring anywhere in the key, not only as the key tail.
        let config = serde_json::json!({
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2
        });
        let mut weights = mlxcel_core::weights::WeightMap::new();
        // Quantized k_proj tensors for a KV-shared layer — all three must be stripped.
        weights.insert(
            "model.layers.2.self_attn.k_proj.linear.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.layers.2.self_attn.k_proj.linear.scales".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        weights.insert(
            "model.layers.2.self_attn.k_proj.linear.biases".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // Quantized v_proj for a KV-shared layer — must also be stripped.
        weights.insert(
            "model.layers.3.self_attn.v_proj.linear.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        // Non-shared layer quantized k_proj — must stay.
        weights.insert(
            "model.layers.1.self_attn.k_proj.linear.weight".to_string(),
            mlxcel_core::from_slice_f32(&[1.0f32], &[1]),
        );
        strip_gemma4_kv_shared_weights(&mut weights, &config);
        assert!(
            !weights.contains_key("model.layers.2.self_attn.k_proj.linear.weight"),
            "Quantized k_proj.linear.weight for KV-shared layer must be stripped"
        );
        assert!(
            !weights.contains_key("model.layers.2.self_attn.k_proj.linear.scales"),
            "Quantized k_proj.linear.scales for KV-shared layer must be stripped"
        );
        assert!(
            !weights.contains_key("model.layers.2.self_attn.k_proj.linear.biases"),
            "Quantized k_proj.linear.biases for KV-shared layer must be stripped"
        );
        assert!(
            !weights.contains_key("model.layers.3.self_attn.v_proj.linear.weight"),
            "Quantized v_proj.linear.weight for KV-shared layer must be stripped"
        );
        assert!(
            weights.contains_key("model.layers.1.self_attn.k_proj.linear.weight"),
            "Quantized k_proj for non-shared layer must not be stripped"
        );
    }
}
