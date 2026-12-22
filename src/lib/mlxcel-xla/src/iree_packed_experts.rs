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

//! Loader side of the packed MoE expert bank (issue #3585).
//!
//! Both engines (`IreeLlama::load` and the ragged batch loader) call
//! [`resolve_packed_experts`] once, after the projection packing decision and
//! before the argument list is fixed, so the emitted graphs and the uploaded
//! buffers read the same `Config::packed_experts` flag. The bank stays packed only
//! when every expert tensor the specs name is an MLX `U32` weight with f16 or bf16
//! metadata that agrees with any other packed projection; otherwise the loader
//! dequantizes the bank at load exactly as before, with one warning. That
//! fallback is refused, before any weight is read, when the f32 bank would not
//! fit in host memory (issue #4196: the mixed 4/6-bit dots.llm1 export would
//! need about 550 GB). A quantized MoE export whose top-level mode is not
//! affine (gpt-oss mxfp4) never keeps its bank packed, so it gets the same
//! host-memory refusal before anything else (issue #4198: gpt-oss-120b mxfp4
//! would need about 458 GB of f32).

use std::path::Path;

use mlxcel_model_spec::quant::QuantMode;
use safetensors::Dtype;

use super::{RuntimeConfig, checkpoint_tensor_dtypes, packed_scale_dtype};
use crate::emitter::{PACKED_EXPERTS_ENV, packed_experts_requested};
use crate::weights::{QuantPart, WeightSpec};

/// Decide the packed expert bank for `cfg` on `device` and record it (with the
/// metadata dtype it implies) in the config.
///
/// # Errors
/// When the bank cannot stay packed and its f32 dequantization would not fit
/// in host memory ([`refuse_unfittable_dequant`], or
/// [`refuse_unfittable_non_affine_bank`] for a non-affine top-level mode).
pub(super) fn resolve_packed_experts(
    model_dir: &Path,
    cfg: &mut RuntimeConfig,
    device: &str,
) -> Result<(), String> {
    if let RuntimeConfig::Dense(config) = cfg
        && config.moe.is_some()
        && let Some(quant) = config.quantization.as_ref()
        && !quant.is_affine()
    {
        // The bank is dequantized at load whatever the env asks for.
        refuse_unfittable_non_affine_bank(
            quant.mode(),
            config.dequantized_expert_bank_bytes(),
            host_total_memory_bytes(),
        )?;
    }
    if !cfg.supports_packed_experts() || !packed_experts_requested(device) {
        return Ok(());
    }
    cfg.set_packed_experts(true);
    match packed_expert_scale_dtype(model_dir, cfg) {
        Ok(dtype) => cfg.set_quant_scale_dtype(dtype),
        Err(error) => {
            let bank_bytes = match cfg {
                RuntimeConfig::Dense(config) => config.dequantized_expert_bank_bytes(),
                RuntimeConfig::Gemma3n(_) => 0,
            };
            refuse_unfittable_dequant(&error, bank_bytes, host_total_memory_bytes())?;
            eprintln!(
                "mlxcel: cannot keep the MoE expert bank packed ({error}); dequantizing it at \
                 load instead (set {PACKED_EXPERTS_ENV}=dequant to skip this check)"
            );
            cfg.set_packed_experts(false);
        }
    }
    Ok(())
}

/// Refuse the dequantize-at-load fallback when the f32 expert bank
/// (`bank_bytes`) exceeds the host's physical memory (`host_bytes`; `None`
/// when unknown, which keeps the fallback). `why` is the reason the bank
/// cannot stay packed, which names the tensor and its spec (for a mixed-width
/// export, the tensor stored at a width other than the top-level one).
fn refuse_unfittable_dequant(
    why: &str,
    bank_bytes: u128,
    host_bytes: Option<u128>,
) -> Result<(), String> {
    match host_bytes {
        Some(host) if bank_bytes > host => Err(format!(
            "the MoE expert bank cannot stay packed: {why}. The packed bank runs one affine \
                 width, so a mixed-width expert bank is not supported, and dequantizing the bank \
                 at load instead needs {:.1} GiB of f32 against {:.1} GiB of host memory; \
                 serve this checkpoint on the MLX backend or re-export it at one expert width",
            gib(bank_bytes),
            gib(host)
        )),
        _ => Ok(()),
    }
}

/// Refuse a quantized MoE checkpoint whose top-level `mode` is not affine
/// (gpt-oss mxfp4) when its f32 expert bank (`bank_bytes`) exceeds the host's
/// physical memory (`host_bytes`; `None` when unknown, which keeps loading).
/// Such a bank is always dequantized at load, so this runs before any weight
/// is read whatever `MLXCEL_XLA_PACKED_EXPERTS` asks for.
fn refuse_unfittable_non_affine_bank(
    mode: QuantMode,
    bank_bytes: u128,
    host_bytes: Option<u128>,
) -> Result<(), String> {
    match host_bytes {
        Some(host) if bank_bytes > host => Err(format!(
            "the MoE expert bank is {} quantized, and the packed expert bank computes the \
             affine formula only, so the bank is dequantized at load; that needs {:.1} GiB of \
             f32 against {:.1} GiB of host memory; serve this checkpoint on the MLX backend",
            mode.as_str(),
            gib(bank_bytes),
            gib(host)
        )),
        _ => Ok(()),
    }
}

/// `bytes` in GiB, for the refusal messages.
fn gib(bytes: u128) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

/// `MemTotal` from `/proc/meminfo` text, in bytes.
fn meminfo_total_bytes(meminfo: &str) -> Option<u128> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let mut fields = line["MemTotal:".len()..].split_whitespace();
    let value: u128 = fields.next()?.parse().ok()?;
    match fields.next() {
        Some("kB") => Some(value * 1024),
        None => Some(value),
        Some(_) => None,
    }
}

/// The host's physical memory, where the kernel reports it (Linux); `None`
/// elsewhere.
fn host_total_memory_bytes() -> Option<u128> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(meminfo_total_bytes)
}

/// The single scale dtype of every packed part once the bank is packed, or why
/// the bank cannot stay packed: a packed weight that is not `U32`, or metadata
/// that is missing, not f16 / bf16, or mixed.
fn packed_expert_scale_dtype(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<crate::emitter::QuantScaleDtype, String> {
    let packed: Vec<String> = cfg
        .weight_specs()
        .into_iter()
        .filter_map(|spec| match spec {
            WeightSpec::QuantRaw {
                name,
                part: QuantPart::Packed,
            } => Some(name),
            _ => None,
        })
        .collect();
    let dtypes = checkpoint_tensor_dtypes(model_dir, cfg, &packed)?;
    for name in &packed {
        match dtypes.get(name) {
            Some(Dtype::U32) => {}
            Some(other) => return Err(format!("{name} is {other:?}, not an MLX-packed U32")),
            None => return Err(format!("{name} is missing from the checkpoint")),
        }
    }
    packed_scale_dtype(model_dir, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_total_is_read_in_bytes() {
        let text = "MemTotal:       127535772 kB\nMemFree:         1000 kB\n";
        assert_eq!(meminfo_total_bytes(text), Some(127_535_772 * 1024));
        assert_eq!(meminfo_total_bytes("MemFree: 1 kB\n"), None);
        assert_eq!(meminfo_total_bytes("MemTotal: x kB\n"), None);
    }

    /// The mixed 4/6-bit dots.llm1 export cannot keep its bank packed, and its
    /// f32 bank does not fit a 121 GiB host: the load is refused by name
    /// instead of allocating (issue #4196). A bank that fits, or an unknown
    /// host size, keeps the dequantize-at-load fallback.
    #[test]
    fn an_unfittable_dequantized_bank_is_refused_by_name() {
        let why = "model.layers.1.mlp.experts.down_proj.weight is affine 6-bit group 64, \
                   but the packed path runs the top-level affine 4-bit group 64";
        let host = Some(121u128 << 30);
        let err = refuse_unfittable_dequant(why, 550u128 << 30, host).unwrap_err();
        for needle in [
            "mixed-width expert bank is not supported",
            "experts.down_proj.weight",
            "6-bit",
            "550.0 GiB",
            "121.0 GiB",
        ] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        assert!(refuse_unfittable_dequant(why, 20u128 << 30, host).is_ok());
        assert!(refuse_unfittable_dequant(why, 550u128 << 30, None).is_ok());
    }

    /// gpt-oss-20b mxfp4 (24 layers, 32 experts, 3 projections of 2880 x 2880)
    /// dequantizes to about 71.2 GiB of f32: refused by name on a 64 GiB host,
    /// loaded on a 121 GiB host or when the host size is unknown (issue #4198).
    #[test]
    fn an_unfittable_mxfp4_bank_is_refused_by_name() {
        let bank: u128 = 24 * 32 * 3 * 2880 * 2880 * 4;
        let err = refuse_unfittable_non_affine_bank(QuantMode::Mxfp4, bank, Some(64u128 << 30))
            .unwrap_err();
        for needle in [
            "mxfp4",
            "affine formula only",
            "71.2 GiB",
            "64.0 GiB",
            "MLX backend",
        ] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        assert!(
            refuse_unfittable_non_affine_bank(QuantMode::Mxfp4, bank, Some(121u128 << 30)).is_ok()
        );
        assert!(refuse_unfittable_non_affine_bank(QuantMode::Mxfp4, bank, None).is_ok());
    }
}
