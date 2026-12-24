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

//! FP8 E4M3 paged KV cache selection for `mlxcel-server` (issue #3666).
//!
//! * [`checkpoint_declares_fp8_kv`] reads a checkpoint's KV cache
//!   quantization: ModelOpt's `hf_quant_config.json`
//!   (`quantization.kv_cache_quant_algo: "FP8"`), or `config.json`'s
//!   `quantization_config` (`kv_cache_quant_algo: "FP8"`, or the
//!   compressed-tensors `kv_cache_scheme: {type: float, num_bits: 8}`).
//! * [`fp8_kv_support`] is the hardware gate: CUDA with compute capability
//!   8.9 or newer (the E4M3 conversion instructions).
//! * [`resolve_server_fp8_kv`] combines them: an explicit `fp8` flag on an
//!   unsupported device is a startup error, while the checkpoint default on
//!   such a device quietly keeps f16, so the same checkpoint still serves on
//!   Metal or an older GPU.
//! * [`read_checkpoint_kv_scales`] loads the per-layer `k_scale` / `v_scale`
//!   scalars a ModelOpt export may carry (`*.k_proj.k_scale`,
//!   `*.v_proj.v_scale`); without them every scale is 1.0, as in vLLM.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use mlxcel_core::cache::{KVCacheMode, PagedKvScale};

/// The startup line for the checkpoint default (asserted by tests).
pub const FP8_FROM_CHECKPOINT_LOG: &str =
    "KV cache dtype: fp8_e4m3 (from checkpoint kv_cache_quant_algo)";

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&crate::models::sanitize_config_json(
        &std::fs::read_to_string(path).ok()?,
    ))
    .ok()
}

fn algo_is_fp8(value: Option<&serde_json::Value>) -> bool {
    value
        .and_then(serde_json::Value::as_str)
        .is_some_and(|algo| algo.eq_ignore_ascii_case("fp8"))
}

/// Whether a `quantization_config` object declares an FP8 KV cache.
fn quant_config_declares_fp8(q: &serde_json::Value) -> bool {
    if algo_is_fp8(q.get("kv_cache_quant_algo")) {
        return true;
    }
    q.get("kv_cache_scheme").is_some_and(|scheme| {
        scheme.get("type").and_then(serde_json::Value::as_str) == Some("float")
            && scheme.get("num_bits").and_then(serde_json::Value::as_u64) == Some(8)
    })
}

/// Whether the checkpoint at `model_path` declares an FP8 KV cache.
#[must_use]
pub fn checkpoint_declares_fp8_kv(model_path: &Path) -> bool {
    if let Some(hf) = read_json(&model_path.join("hf_quant_config.json"))
        && algo_is_fp8(
            hf.get("quantization")
                .and_then(|q| q.get("kv_cache_quant_algo")),
        )
    {
        return true;
    }
    let Some(config) = read_json(&model_path.join("config.json")) else {
        return false;
    };
    [
        config.get("quantization_config"),
        config
            .get("text_config")
            .and_then(|t| t.get("quantization_config")),
    ]
    .into_iter()
    .flatten()
    .any(quant_config_declares_fp8)
}

/// Whether this device can store the paged KV pool as FP8: CUDA, compute
/// capability 8.9 or newer. `cuda_cc` is `None` off CUDA.
pub fn fp8_kv_support(cuda_cc: Option<(u32, u32)>) -> Result<(), String> {
    match cuda_cc {
        Some((major, minor)) if (major, minor) >= (8, 9) => Ok(()),
        Some((major, minor)) => Err(format!(
            "fp8 KV cache needs a CUDA GPU with compute capability 8.9 or newer (sm_89+); this \
             device is sm_{major}{minor} (compute capability {major}.{minor}). Use \
             `--cache-type-k f16 --cache-type-v f16`"
        )),
        None => Err(
            "fp8 KV cache is available on the CUDA backend only (sm_89+); this backend has no \
             fp8 paged KV storage. Use `--cache-type-k f16 --cache-type-v f16`"
                .to_string(),
        ),
    }
}

/// The KV cache mode the server runs and the line to log about the FP8
/// choice, if any.
///
/// * `requested` is the mode from the flags (`Fp16` when none were given);
///   `flags_given` says whether any KV flag was passed.
/// * An explicit `Fp8E4m3` on an unsupported device is an error.
/// * No flag and an FP8 checkpoint: `Fp8E4m3` on a supported device with
///   [`FP8_FROM_CHECKPOINT_LOG`], `Fp16` with an info line otherwise.
pub fn resolve_server_fp8_kv(
    requested: KVCacheMode,
    flags_given: bool,
    checkpoint_fp8: bool,
    support: Result<(), String>,
) -> Result<(KVCacheMode, Option<String>), String> {
    if requested == KVCacheMode::Fp8E4m3 {
        support?;
        return Ok((requested, None));
    }
    if flags_given || !checkpoint_fp8 {
        return Ok((requested, None));
    }
    match support {
        Ok(()) => Ok((
            KVCacheMode::Fp8E4m3,
            Some(FP8_FROM_CHECKPOINT_LOG.to_string()),
        )),
        Err(reason) => Ok((
            requested,
            Some(format!(
                "the checkpoint declares an fp8 KV cache (kv_cache_quant_algo), kept at \
                 {requested}: {reason}"
            )),
        )),
    }
}

/// Refuse [`KVCacheMode::Fp8E4m3`] on an entry point with no paged pool
/// (`mlxcel generate`, the chat REPL, `bench_decode`): fp8 KV is the server
/// pool's storage, and silently running f16 would misreport the cache.
pub fn reject_fp8_without_pool(mode: KVCacheMode, entry: &str) -> Result<KVCacheMode, String> {
    if mode == KVCacheMode::Fp8E4m3 {
        return Err(format!(
            "--cache-type-k/--cache-type-v fp8 is served by mlxcel-server's paged KV pool \
             (CUDA sm_89+); {entry} keeps dense KV caches, which store f16 or int8/turbo. Use \
             mlxcel-server, or drop the fp8 flags"
        ));
    }
    Ok(mode)
}

/// Layer index of a checkpoint tensor name (`...layers.<i>....`).
fn layer_index(name: &str) -> Option<usize> {
    let rest = &name[name.find("layers.")? + "layers.".len()..];
    rest.split('.').next()?.parse().ok()
}

/// Which side a scale tensor name belongs to: `Some(false)` for K,
/// `Some(true)` for V.
fn scale_side(name: &str) -> Option<bool> {
    if name.ends_with("k_proj.k_scale") || name.ends_with("self_attn.k_scale") {
        Some(false)
    } else if name.ends_with("v_proj.v_scale") || name.ends_with("self_attn.v_scale") {
        Some(true)
    } else {
        None
    }
}

/// Read one scalar tensor's value from a safetensors file by name, from the
/// header alone (no weight load).
fn read_scalar(
    file: &mut std::fs::File,
    header: &serde_json::Value,
    data_start: u64,
    name: &str,
) -> Option<f32> {
    let entry = header.get(name)?;
    let dtype = entry.get("dtype")?.as_str()?;
    let offsets = entry.get("data_offsets")?.as_array()?;
    let begin = offsets.first()?.as_u64()?;
    let end = offsets.get(1)?.as_u64()?;
    let width = match dtype {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => return None,
    };
    if end < begin + width {
        return None;
    }
    let mut buf = [0u8; 4];
    file.seek(SeekFrom::Start(data_start + begin)).ok()?;
    file.read_exact(&mut buf[..width as usize]).ok()?;
    Some(match dtype {
        "F32" => f32::from_le_bytes(buf),
        "F16" => f16_bits_to_f32(u16::from_le_bytes([buf[0], buf[1]])),
        _ => f32::from_bits(u32::from(u16::from_le_bytes([buf[0], buf[1]])) << 16),
    })
}

/// IEEE half bits to f32.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let mant = f32::from(h & 0x3ff);
    sign * match exp {
        0 => mant * 2f32.powi(-24),
        31 if mant == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mant / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Read the safetensors header of `path`: `(header, data section offset)`.
fn read_header(file: &mut std::fs::File) -> Option<(serde_json::Value, u64)> {
    let mut len = [0u8; 8];
    file.read_exact(&mut len).ok()?;
    let len = u64::from_le_bytes(len);
    // A header is small; refuse anything absurd rather than allocate it.
    if len > 256 * 1024 * 1024 {
        return None;
    }
    let mut header = vec![0u8; usize::try_from(len).ok()?];
    file.read_exact(&mut header).ok()?;
    Some((serde_json::from_slice(&header).ok()?, 8 + len))
}

/// Per-layer `k_scale` / `v_scale` from the checkpoint, or `None` when it has
/// none (every scale then stays 1.0). Layers without a scale keep 1.0; a
/// non-finite or non-positive value is ignored with the same default.
#[must_use]
pub fn read_checkpoint_kv_scales(
    model_path: &Path,
    num_layers: usize,
) -> Option<Vec<PagedKvScale>> {
    // tensor name -> shard file
    let mut names: HashMap<String, String> = HashMap::new();
    if let Some(index) = read_json(&model_path.join("model.safetensors.index.json")) {
        for (name, file) in index.get("weight_map")?.as_object()? {
            if scale_side(name).is_some()
                && let Some(file) = file.as_str()
                && mlxcel_model_spec::shard::is_plain_shard_name(file)
            {
                names.insert(name.clone(), file.to_string());
            }
        }
    } else {
        let single = model_path.join("model.safetensors");
        let mut file = std::fs::File::open(&single).ok()?;
        let (header, _) = read_header(&mut file)?;
        for name in header.as_object()?.keys() {
            if scale_side(name).is_some() {
                names.insert(name.clone(), "model.safetensors".to_string());
            }
        }
    }
    if names.is_empty() {
        return None;
    }
    let mut scales = vec![PagedKvScale::default(); num_layers];
    let mut by_file: HashMap<&str, Vec<&str>> = HashMap::new();
    for (name, file) in &names {
        by_file
            .entry(file.as_str())
            .or_default()
            .push(name.as_str());
    }
    let mut found = false;
    let mut skipped: Vec<String> = Vec::new();
    for (file_name, tensors) in by_file {
        let Ok(mut file) = std::fs::File::open(model_path.join(file_name)) else {
            continue;
        };
        let Some((header, data_start)) = read_header(&mut file) else {
            continue;
        };
        for name in tensors {
            let (Some(layer), Some(is_v)) = (layer_index(name), scale_side(name)) else {
                continue;
            };
            let Some(value) = read_scalar(&mut file, &header, data_start, name) else {
                continue;
            };
            if layer >= num_layers || !value.is_finite() || value <= 0.0 {
                skipped.push(name.to_string());
                continue;
            }
            if is_v {
                scales[layer].v = value;
            } else {
                scales[layer].k = value;
            }
            found = true;
        }
    }
    if !skipped.is_empty() {
        skipped.sort();
        tracing::warn!(
            skipped = skipped.len(),
            first = %skipped[0],
            "fp8_e4m3 checkpoint KV scales ignored (layer beyond the {num_layers} pooled \
             layers, or not finite and positive); those layers use scale 1.0"
        );
    }
    found.then_some(scales)
}

/// Refuse fp8 KV together with `--kv-bits` batch KV quantization: that
/// table drives its own (int8 or Turbo) cache layout, which never stores the
/// pool's fp16 rows, so fp8 would not apply while the plan counts one byte.
///
/// # Errors
///
/// Both are requested.
pub fn reject_fp8_with_batch_kv_quant(
    mode: KVCacheMode,
    batch_kv_quant_enabled: bool,
) -> Result<(), String> {
    if mode == KVCacheMode::Fp8E4m3 && batch_kv_quant_enabled {
        return Err(
            "--cache-type-k/--cache-type-v fp8 cannot be combined with --kv-bits: batch KV \
             quantization keeps its own int8/Turbo cache layout. Drop --kv-bits for fp8, or \
             drop the fp8 flags"
                .to_string(),
        );
    }
    Ok(())
}

/// Whether a server worker stores its paged pool as FP8, decided once before
/// the memory plan so the plan, the block budget and the pool dtype agree
/// (issue #3666).
#[derive(Debug, Clone, PartialEq)]
pub struct PagedFp8Decision {
    /// Store FP8 in the pool and plan one byte per pooled element.
    pub apply: bool,
    /// Validated per-layer scales (`None` = 1.0 everywhere).
    pub scales: Option<Vec<PagedKvScale>>,
    /// Operator-facing warning when fp8 was requested but is not applied, or
    /// its scales were dropped.
    pub warning: Option<String>,
}

/// What a worker does with a requested FP8 pool.
///
/// * `kv_in_pool`: the model's KV lives in the paged pool on this path.
/// * `disaggregated`: a prefill-only or decode-only node, whose block
///   handoff ships f16 blocks without scales.
/// * `batch_kv_quant`: `--kv-bits` per-batch quantization is on; its layout
///   (int8 or Turbo) is not pool-backed fp16, so nothing would store fp8.
/// * `scales` / `pool_layers`: checkpoint scales and the pool's layer count;
///   a set that does not validate falls back to 1.0 with a warning.
#[must_use]
pub fn decide_paged_fp8(
    requested: bool,
    kv_in_pool: bool,
    disaggregated: bool,
    batch_kv_quant: bool,
    scales: Option<Vec<PagedKvScale>>,
    pool_layers: usize,
) -> PagedFp8Decision {
    let off = |reason: &str| PagedFp8Decision {
        apply: false,
        scales: None,
        warning: Some(format!(
            "fp8_e4m3 KV is not applied: {reason}; KV stays f16 and is planned at f16"
        )),
    };
    if !requested {
        return PagedFp8Decision {
            apply: false,
            scales: None,
            warning: None,
        };
    }
    if disaggregated {
        return off("disaggregated serving hands off f16 blocks without scales");
    }
    if batch_kv_quant {
        return off("--kv-bits batch KV quantization keeps its own cache layout");
    }
    if !kv_in_pool {
        return off(
            "this model keeps its KV caches outside the paged pool on this path \
             (for Gemma 4, MLXCEL_PAGED_SLIDING=0 keeps them out of the pool)",
        );
    }
    match scales {
        Some(scales) => match mlxcel_core::cache::validate_paged_kv_scales(&scales, pool_layers) {
            Ok(()) => PagedFp8Decision {
                apply: true,
                scales: Some(scales),
                warning: None,
            },
            Err(reason) => PagedFp8Decision {
                apply: true,
                scales: None,
                warning: Some(format!(
                    "fp8_e4m3 checkpoint KV scales not used ({reason}); every layer falls \
                     back to scale 1.0"
                )),
            },
        },
        None => PagedFp8Decision {
            apply: true,
            scales: None,
            warning: None,
        },
    }
}

#[cfg(test)]
#[path = "kv_fp8_tests.rs"]
mod tests;
