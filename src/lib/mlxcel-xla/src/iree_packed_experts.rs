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

//! Loader side of the packed MoE expert bank (issue #3585) and the host-memory
//! guard of the f32 bank (issue #4243).
//!
//! Both engines (`IreeLlama::load` and the ragged batch loader) call
//! [`resolve_packed_experts`] once, after the projection packing decision and
//! before the argument list is fixed, so the emitted graphs and the uploaded
//! buffers read the same `Config::packed_experts` flag and the same per-tensor
//! `Config::packed_expert_specs`. The bank stays packed only when every expert
//! tensor the specs name is an MLX `U32` weight the graph can unpack: affine at 1,
//! 2, 4 or 8 bits, whatever the other experts and the top level have (issue
//! #4298), with f16, bf16 or f32 metadata that agrees with every other packed
//! part, or block-float with uint8 scales (issues #4249, #4280); otherwise the loader
//! materializes the bank as f32, for one of the reasons in [`F32BankReason`].
//!
//! Every f32 outcome goes through [`refuse_unfittable_f32_bank`] before any
//! weight is read, whichever way the decision was reached, so a checkpoint whose
//! f32 bank exceeds host memory is refused by name instead of allocated (the
//! mixed 4/6-bit dots.llm1 export would need about 550 GB, issue #4196;
//! gpt-oss-120b mxfp4 about 458 GB when dequantized; Llama 4 Scout 4-bit under
//! `MLXCEL_XLA_QUANT_EXPERTS=dequant` about 410 GB, issue #4243). A new way to
//! end up with an f32 bank is a new [`F32BankReason`], not a new guard. The bank
//! is sized from the config; the loader's shape check (`checkpoint_shapes`, issue
//! #4272) refuses a checkpoint whose tensors do not have the shapes the config
//! declares, so the config's size is the size that gets allocated.

use std::path::Path;

use mlxcel_model_spec::quant::QuantSpec;
use safetensors::Dtype;

use super::{RuntimeConfig, checkpoint_tensor_dtypes, packed_scale_dtype, quant_load};
use crate::emitter::{
    PACKED_EXPERTS_ENV, PackedExpertSpecs, QuantScaleDtype, packed_experts_default,
    packed_experts_with_override,
};
use crate::weights::QuantPart;

/// What the packed bank runs, for the messages of a bank it cannot.
const PACKABLE: &str = "The packed bank runs affine experts of 1, 2, 4 or 8 bits that share one \
                        f16, bf16 or f32 scale dtype, or mxfp4, nvfp4 or mxfp8 experts with U8 scales";

/// Decide the packed expert bank for `cfg` on `device` and record it (with the
/// tensors' specs and the metadata dtype) in the config.
///
/// # Errors
/// When an f32 bank would not fit in host memory
/// ([`refuse_unfittable_f32_bank`]), or the reader requires packed experts.
pub(super) fn resolve_packed_experts(
    model_dir: &Path,
    cfg: &mut RuntimeConfig,
    device: &str,
) -> Result<(), String> {
    let raw = std::env::var(PACKED_EXPERTS_ENV).ok();
    resolve_with_host(
        model_dir,
        cfg,
        device,
        raw.as_deref(),
        host_total_memory_bytes(),
    )
}

/// [`resolve_packed_experts`] with the raw [`PACKED_EXPERTS_ENV`] value and the
/// host's physical memory passed in, so unit tests cover every load path
/// without mutating the process env or allocating a bank.
fn resolve_with_host(
    model_dir: &Path,
    cfg: &mut RuntimeConfig,
    device: &str,
    raw: Option<&str>,
    host_bytes: Option<u128>,
) -> Result<(), String> {
    // Gemma3n has no expert bank.
    let RuntimeConfig::Dense(config) = &*cfg else {
        return Ok(());
    };
    if config.moe.is_none() {
        return Ok(());
    }
    let bank_bytes = config.dequantized_expert_bank_bytes();
    // A reader may require the packed ABI even on hosts whose *total*
    // physical memory exceeds the f32 bank size (#4280).
    let packed_only = config
        .quantization
        .as_ref()
        .is_some_and(|q| q.plan().header_block_float_experts());
    let reason = if !config.supports_packed_experts() {
        match config.quantization.as_ref() {
            Some(quant) => F32BankReason::UnpackableMode(quant.packed_spec()),
            None => F32BankReason::Unquantized,
        }
    } else if packed_experts_with_override(device, raw) {
        match probe_packed_bank(model_dir, cfg) {
            Ok((dtype, specs)) => {
                cfg.set_packed_experts(Some(specs));
                cfg.set_quant_scale_dtype(dtype);
                return Ok(());
            }
            Err(blocker) => F32BankReason::CannotPack(blocker),
        }
    } else {
        // Whether the bank could stay packed only matters to a refusal: it
        // decides whether changing the switch is a remedy.
        let blocker = (packed_only || exceeds_host(bank_bytes, host_bytes))
            .then(|| probe_packed_bank(model_dir, cfg).err())
            .flatten();
        F32BankReason::NotRequested {
            device: device.to_string(),
            blocker,
        }
    };
    refuse_unfittable_f32_bank(&reason, bank_bytes, host_bytes)?;
    if packed_only {
        return Err(format!(
            "{}; this reader requires the packed block-float expert bank (nvfp4/mxfp8), refusing {:.1} GiB of f32; {}",
            reason.cause(),
            gib(bank_bytes),
            reason.remedy()
        ));
    }
    if let F32BankReason::CannotPack(blocker) = &reason {
        eprintln!(
            "mlxcel: cannot keep the MoE expert bank packed ({blocker}). {PACKABLE}; \
             dequantizing it at load instead (set {PACKED_EXPERTS_ENV}=dequant to skip this check)"
        );
    }
    Ok(())
}

/// Why the loader materializes the MoE expert bank as f32.
#[derive(Debug)]
pub(super) enum F32BankReason {
    /// The top-level block-float spec is not a supported packing.
    UnpackableMode(QuantSpec),
    /// The checkpoint is not quantized, and the bank is widened to f32.
    Unquantized,
    /// The packed bank was not requested: [`PACKED_EXPERTS_ENV`] is `dequant`,
    /// or `device` never keeps the bank packed. `blocker` is why the bank could
    /// not have stayed packed anyway, when that was probed and is the case.
    NotRequested {
        device: String,
        blocker: Option<String>,
    },
    /// The packed bank was requested and cannot serve this checkpoint. The
    /// text names the tensor and its spec (for a mixed 4/6-bit export, the
    /// 6-bit tensor).
    CannotPack(String),
    /// The SSM model check (`load_host_weights`, issue #4272) keeps every
    /// weight of the model, not only the bank, in host memory as f32.
    ModelCheck,
}

impl F32BankReason {
    /// The refusal's opening clause: what the bank is and why it becomes f32.
    fn cause(&self) -> String {
        match self {
            Self::UnpackableMode(spec) => format!(
                "the MoE expert bank declares an invalid block-float layout ({spec}), so the bank is dequantized at load"
            ),
            Self::Unquantized => "the MoE expert bank is not quantized, and the bf16/f16 bank is \
                                  widened to f32 at load"
                .to_string(),
            Self::NotRequested { device, blocker } => {
                let switch = if packed_experts_default(device) {
                    format!("{PACKED_EXPERTS_ENV}=dequant is set")
                } else {
                    format!("the packed expert bank is not available on {device}")
                };
                let blocker = blocker.as_ref().map_or_else(String::new, |why| {
                    format!(", and it could not stay packed either: {why}. {PACKABLE}")
                });
                format!("the MoE expert bank is dequantized at load because {switch}{blocker}")
            }
            Self::CannotPack(why) => format!(
                "the MoE expert bank cannot stay packed: {why}. {PACKABLE}, and the bank is \
                 dequantized at load instead"
            ),
            Self::ModelCheck => {
                "the model check holds every weight as f32 in host memory".to_string()
            }
        }
    }

    /// What the user can do about the refusal.
    fn remedy(&self) -> String {
        match self {
            Self::UnpackableMode(_) | Self::Unquantized => {
                "serve this checkpoint on the MLX backend".to_string()
            }
            Self::NotRequested {
                device,
                blocker: None,
            } if packed_experts_default(device) => format!(
                "unset {PACKED_EXPERTS_ENV} to keep the bank packed, or serve this checkpoint on \
                 the MLX backend"
            ),
            Self::NotRequested { blocker: None, .. } => {
                "serve this checkpoint on the MLX backend".to_string()
            }
            Self::NotRequested { .. } | Self::CannotPack(_) => {
                "serve this checkpoint on the MLX backend or re-export its experts at 1, 2, 4 or 8 \
                 bits with one f16, bf16 or f32 scale dtype, or in mxfp4"
                    .to_string()
            }
            Self::ModelCheck => {
                "run the check on a smaller checkpoint or on a host with more memory".to_string()
            }
        }
    }
}

/// The one host-memory guard of the f32 expert bank: refuse the load when the
/// bank (`bank_bytes`, `Config::dequantized_expert_bank_bytes`) exceeds the
/// host's physical memory (`host_bytes`; `None` when unknown, which keeps
/// loading). The limit is the total, not what is available now, so the answer
/// for a checkpoint does not depend on what else the host is running.
pub(super) fn refuse_unfittable_f32_bank(
    reason: &F32BankReason,
    bank_bytes: u128,
    host_bytes: Option<u128>,
) -> Result<(), String> {
    match host_bytes {
        Some(host) if exceeds_host(bank_bytes, host_bytes) => Err(format!(
            "{}; that needs {:.1} GiB of f32 against {:.1} GiB of host memory; {}",
            reason.cause(),
            gib(bank_bytes),
            gib(host),
            reason.remedy()
        )),
        _ => Ok(()),
    }
}

/// Whether the f32 bank is larger than a known host memory size.
fn exceeds_host(bank_bytes: u128, host_bytes: Option<u128>) -> bool {
    host_bytes.is_some_and(|host| bank_bytes > host)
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

/// The host's physical memory: `MemTotal` on Linux, `hw.memsize` on macOS (the
/// only host of the `metal` device); `None` elsewhere.
pub(super) fn host_total_memory_bytes() -> Option<u128> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(meminfo_total_bytes)
        .or_else(|| {
            mlxcel_core::host_memory::host_memory_status()
                .map(|status| u128::from(status.total_bytes))
        })
}

/// The scale dtype of `cfg` with its bank declared packed, and the spec of each
/// expert tensor. Leaves the bank undeclared: the caller records the decision.
fn probe_packed_bank(
    model_dir: &Path,
    cfg: &mut RuntimeConfig,
) -> Result<(QuantScaleDtype, PackedExpertSpecs), String> {
    cfg.set_packed_experts(Some(PackedExpertSpecs::new()));
    let probed = packed_parts_specs(model_dir, cfg).and_then(|specs| {
        // The specs decide which experts have biases, so they come first.
        cfg.set_packed_experts(Some(specs.clone()));
        Ok((packed_scale_dtype(model_dir, cfg)?, specs))
    });
    cfg.set_packed_experts(None);
    probed
}

/// The single scale dtype of every part `cfg` declares packed outside the expert
/// bank (the per-layer embedding table, the projections), or why they cannot all
/// stay packed: a packed weight that is not `U32` or not in the top-level spec,
/// or metadata that is missing, of an unsupported dtype, or mixed.
pub(super) fn packed_parts_scale_dtype(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<QuantScaleDtype, String> {
    packed_parts_specs(model_dir, cfg)?;
    packed_scale_dtype(model_dir, cfg)
}

/// [`quant_load::resolve_packed_specs`] once every weight `cfg` declares packed
/// is known to be an MLX `U32` tensor.
fn packed_parts_specs(model_dir: &Path, cfg: &RuntimeConfig) -> Result<PackedExpertSpecs, String> {
    let packed: Vec<String> = cfg
        .weight_specs()
        .into_iter()
        .filter_map(|spec| match spec.quant_raw_part() {
            Some((name, QuantPart::Packed)) => Some(name.to_string()),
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
    quant_load::resolve_packed_specs(model_dir, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_shards::tests::{RawTensor, temp_dir, write_shard};
    use crate::emitter::{Config, ExpertSlot, QuantConfig};
    use mlxcel_model_spec::quant::QuantMode;

    const DOTS1: &str = include_str!("../assets/dots1-tiny/config.json");
    const LLAMA4: &str = include_str!("../assets/llama4-tiny/config.json");
    /// The host the issues were reported on.
    const HOST: Option<u128> = Some(121u128 << 30);

    /// `base` with `overrides` set at its top level.
    fn with_keys(base: &str, overrides: &[(&str, usize)]) -> String {
        let mut v: serde_json::Value = serde_json::from_str(base).unwrap();
        for (key, value) in overrides {
            v[*key] = serde_json::json!(value);
        }
        v.to_string()
    }

    fn dense(json: &str, quantization: Option<QuantConfig>) -> RuntimeConfig {
        let mut config = Config::from_json_str(json).unwrap();
        config.quantization = quantization;
        RuntimeConfig::Dense(Box::new(config))
    }

    fn bank_bytes(cfg: &RuntimeConfig) -> u128 {
        match cfg {
            RuntimeConfig::Dense(config) => config.dequantized_expert_bank_bytes(),
            RuntimeConfig::Gemma3n(_) => 0,
        }
    }

    fn is_packed(cfg: &RuntimeConfig) -> bool {
        matches!(cfg, RuntimeConfig::Dense(config) if config.packed_expert_bank())
    }

    /// Llama 4 Scout's expert bank dimensions, about 410 GB of f32.
    fn scout(quantization: Option<QuantConfig>) -> RuntimeConfig {
        let json = with_keys(
            LLAMA4,
            &[
                ("hidden_size", 5120),
                ("intermediate_size", 8192),
                ("intermediate_size_mlp", 16384),
                ("num_local_experts", 16),
                ("num_hidden_layers", 48),
                ("interleave_moe_layer_step", 1),
            ],
        );
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        for key in ["moe_layers", "no_rope_layers", "layer_types"] {
            value.as_object_mut().unwrap().remove(key);
        }
        let cfg = dense(&value.to_string(), quantization);
        assert_eq!(bank_bytes(&cfg), 48 * 3 * 5120 * (17 * 8192) * 4);
        cfg
    }

    /// A tiny dots1 config whose groups fit its widths, and a directory with its
    /// expert bank at `bits` in groups of 32 with `meta` scales and biases. Each
    /// `(pattern, bits, group)` of `differs` overrides the projections whose
    /// name contains `pattern`, in the config and in the tensors.
    fn dots1_checkpoint(
        tag: &str,
        bits: usize,
        differs: &[(&str, usize, usize)],
        meta: &'static str,
    ) -> (std::path::PathBuf, RuntimeConfig) {
        let json = with_keys(
            DOTS1,
            &[
                ("hidden_size", 32),
                ("moe_intermediate_size", 32),
                ("intermediate_size", 32),
            ],
        );
        let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
        value["quantization"] = serde_json::json!({"group_size": 32, "bits": bits});
        let mut packed = Config::from_json_str(&value.to_string()).unwrap();
        packed.declare_packed_experts(true);
        let experts = packed.moe.as_ref().unwrap().n_experts;
        let mut tensors: Vec<RawTensor> = Vec::new();
        for spec in crate::weights::weight_specs(&packed) {
            let Some((name, part)) = spec.quant_raw_part() else {
                continue;
            };
            let stem = name.rsplit_once('.').unwrap().0;
            let differs = differs.iter().find(|(pattern, ..)| stem.contains(pattern));
            let (bits, group) = differs.map_or((bits, 32), |&(_, bits, group)| (bits, group));
            if differs.is_some() {
                value["quantization"][stem] =
                    serde_json::json!({"group_size": group, "bits": bits});
            }
            let (rows, cols) = match stem.contains("shared_experts") {
                true if stem.ends_with("down_proj") => (32, 64),
                true => (64, 32),
                false => (32, 32),
            };
            let (dtype, width, size) = match part {
                QuantPart::Packed => ("U32", cols * bits / 32, 4),
                QuantPart::GlobalScale => unreachable!("affine fixture"),
                QuantPart::Scales | QuantPart::Biases => {
                    (meta, cols / group, if meta == "F32" { 4 } else { 2 })
                }
            };
            let mut shape = vec![rows, width];
            if !stem.contains("shared_experts") {
                shape.insert(0, experts);
            }
            let len = shape.iter().product::<usize>() * size;
            tensors.push((name.to_string(), dtype, shape, vec![0; len]));
        }
        let dir = temp_dir(tag);
        write_shard(&dir.join("model.safetensors"), &tensors);
        let config = Config::from_json_str(&value.to_string()).unwrap();
        (dir, RuntimeConfig::Dense(Box::new(config)))
    }

    /// The spec the config records for each expert projection of its MoE layers.
    fn recorded(cfg: &RuntimeConfig) -> Vec<(usize, ExpertSlot, QuantSpec)> {
        let RuntimeConfig::Dense(config) = cfg else {
            unreachable!()
        };
        (0..config.n_layers)
            .flat_map(|layer| {
                crate::weights::moe_projection_names(config, layer)
                    .into_iter()
                    .map(move |(slot, _)| (layer, slot))
            })
            .map(|(layer, slot)| {
                assert!(config.packed_expert_specs.contains_key(&(layer, slot)));
                (layer, slot, config.packed_expert_spec(layer, slot).unwrap())
            })
            .collect()
    }

    /// Affine experts of 1, 2, 4 and 8 bits stay packed whatever the other
    /// experts and the top level have, and the config records each tensor's own
    /// spec (issue #4298). The f32 bank would not fit, so a fallback would be
    /// refused.
    #[test]
    fn a_bank_of_word_aligned_widths_stays_packed() {
        type Differs = &'static [(&'static str, usize, usize)];
        type Want = fn(usize, ExpertSlot) -> (usize, usize);
        let cases: [(&str, usize, Differs, Want); 6] = [
            // mlx-lm's default GraniteMoE export.
            ("down", 4, &[(".experts.down_proj", 8, 32)], |_, slot| {
                (if slot == ExpertSlot::Down { 8 } else { 4 }, 32)
            }),
            // An OptiQ-style export: one sensitive layer.
            ("layer", 4, &[("layers.2.", 8, 32)], |layer, _| {
                (if layer == 2 { 8 } else { 4 }, 32)
            }),
            // A uniform bank that only differs from the top level.
            ("uniform", 8, &[("experts.", 4, 32)], |_, _| (4, 32)),
            // The top level itself could not pack.
            ("top", 6, &[("experts.", 4, 32)], |_, _| (4, 32)),
            ("shared", 4, &[(".shared_experts.", 8, 16)], |_, slot| {
                if slot.is_shared() { (8, 16) } else { (4, 32) }
            }),
            (
                "narrow",
                4,
                &[(".experts.up_proj", 2, 16), (".experts.gate_proj", 1, 32)],
                |_, slot| match slot {
                    ExpertSlot::Up => (2, 16),
                    ExpertSlot::Gate => (1, 32),
                    _ => (4, 32),
                },
            ),
        ];
        for (tag, bits, differs, want) in cases {
            let (dir, mut cfg) = dots1_checkpoint(&format!("mixed-{tag}"), bits, differs, "BF16");
            let host = Some(bank_bytes(&cfg) - 1);
            resolve_with_host(&dir, &mut cfg, "cuda", None, host)
                .unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert!(is_packed(&cfg), "{tag}");
            assert_eq!(cfg.quant_scale_dtype(), QuantScaleDtype::Bf16, "{tag}");
            let specs = recorded(&cfg);
            assert_eq!(specs.len(), 2 * 6, "{tag}: two MoE layers");
            for (layer, slot, spec) in specs {
                let (bits, group) = want(layer, slot);
                assert_eq!(
                    spec,
                    QuantSpec::affine(bits, group),
                    "{tag} {layer} {slot:?}"
                );
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// The graph sizes a packed bank from config.json, so a tensor of another
    /// width is named here instead of reaching the compiler.
    #[test]
    fn a_bank_of_another_width_than_the_config_does_not_pack() {
        let (dir, mut cfg) = dots1_checkpoint("other-width", 4, &[], "BF16");
        let RuntimeConfig::Dense(config) = &mut cfg else {
            unreachable!()
        };
        config.moe.as_mut().unwrap().intermediate = 64;
        cfg.set_packed_experts(Some(PackedExpertSpecs::new()));
        let err = quant_load::resolve_packed_specs(&dir, &cfg).unwrap_err();
        assert!(
            err.contains("experts.down_proj.weight") && err.contains("input width 64"),
            "{err}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A quantized bank that is not requested packed is dequantized, so an
    /// unfittable one is refused, naming the switch that turned packing off
    /// (issue #4243). Llama 4 Scout would otherwise allocate about 410 GB.
    #[test]
    fn an_unfittable_bank_that_is_not_requested_packed_is_refused() {
        let missing = Path::new("/nonexistent/llama-4-scout");
        for (device, raw, cause) in [
            (
                "cuda",
                Some("dequant"),
                "MLXCEL_XLA_QUANT_EXPERTS=dequant is set",
            ),
            ("metal", None, "not available on metal"),
            ("metal", Some("packed"), "not available on metal"),
        ] {
            let mut cfg = scout(Some(QuantConfig::affine(4, 64)));
            let err = resolve_with_host(missing, &mut cfg, device, raw, HOST).unwrap_err();
            for needle in [cause, "382.5 GiB", "121.0 GiB", "MLX backend"] {
                assert!(err.contains(needle), "{needle} in {err}");
            }
            // An unknown host size and a host the bank fits keep loading.
            for host in [None, Some(bank_bytes(&cfg))] {
                resolve_with_host(missing, &mut cfg, device, raw, host).unwrap();
                assert!(!is_packed(&cfg));
            }
        }
    }

    /// The remedy names the switch only when unsetting it would help: the bank
    /// can stay packed, and the device runs the packed bank.
    #[test]
    fn a_refusal_suggests_the_packed_bank_only_where_it_works() {
        let (dir, mut cfg) = dots1_checkpoint("guard-one-width", 4, &[], "F16");
        let host = Some(bank_bytes(&cfg) - 1);
        let mut refuse = |device: &str| {
            resolve_with_host(&dir, &mut cfg, device, Some("dequant"), host).unwrap_err()
        };
        let cuda = refuse("cuda");
        assert!(cuda.contains("unset MLXCEL_XLA_QUANT_EXPERTS"), "{cuda}");
        let metal = refuse("metal");
        assert!(!metal.contains("unset"), "{metal}");
        // Requested packed, the same bank on the same host loads packed.
        resolve_with_host(&dir, &mut cfg, "cuda", None, host).unwrap();
        assert!(is_packed(&cfg));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// f32 scales and biases, as LFM2-MoE stores them, keep the bank packed and
    /// are declared f32 (issue #4250).
    #[test]
    fn a_bank_with_f32_scales_stays_packed() {
        let (dir, mut cfg) = dots1_checkpoint("f32-scales", 4, &[], "F32");
        // The f32 bank would not fit, so a fallback would be refused.
        let host = Some(bank_bytes(&cfg) - 1);
        resolve_with_host(&dir, &mut cfg, "cuda", None, host).unwrap();
        assert!(is_packed(&cfg));
        assert_eq!(
            cfg.quant_scale_dtype(),
            crate::emitter::QuantScaleDtype::F32
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The tiny gpt-oss config with an mxfp4 bank, and a directory holding that
    /// bank, except `affine`, stored as affine 4-bit group 32 with f16 metadata.
    fn mxfp4_checkpoint(tag: &str, affine: Option<&str>) -> (std::path::PathBuf, RuntimeConfig) {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../assets/gpt-oss-mxfp4-tiny/config.json")).unwrap();
        if let Some(stem) = affine {
            value["quantization"][stem] =
                serde_json::json!({"group_size": 32, "bits": 4, "mode": "affine"});
        }
        let config = Config::from_json_str(&value.to_string()).unwrap();
        let mut tensors: Vec<RawTensor> = Vec::new();
        for layer in 0..config.n_layers {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
                let mut push = |part: &str, dtype: &'static str, cols: usize, size: usize| {
                    let bytes = vec![0; 8 * 64 * cols * size];
                    tensors.push((format!("{stem}.{part}"), dtype, vec![8, 64, cols], bytes));
                };
                push("weight", "U32", 8, 4);
                if affine == Some(stem.as_str()) {
                    push("scales", "F16", 2, 2);
                    push("biases", "F16", 2, 2);
                } else {
                    push("scales", "U8", 2, 1);
                }
            }
        }
        let dir = temp_dir(tag);
        write_shard(&dir.join("model.safetensors"), &tensors);
        (dir, RuntimeConfig::Dense(Box::new(config)))
    }

    fn block_float_config() -> RuntimeConfig {
        dense(
            include_str!("../assets/gpt-oss-mxfp4-tiny/config.json"),
            Some(QuantConfig::affine(4, 64).with_packed_block_float_experts()),
        )
    }

    fn global_vector(offset: u8) -> Vec<u8> {
        (1..=8)
            .flat_map(|e| f32::from(offset + e).to_le_bytes())
            .collect()
    }

    /// A complete tiny checkpoint with NVFP4 for the selected projections
    /// and MXFP8 for the rest of the bank.
    fn block_float_tensors(base: &RuntimeConfig, nv: impl Fn(&str) -> bool) -> Vec<RawTensor> {
        let mut tensors: Vec<RawTensor> = Vec::new();
        for (spec, shape) in base.graph_weight_shapes().unwrap() {
            let name = spec.tensor_name();
            if name.contains(".mlp.experts.") && name.ends_with(".weight") {
                assert_eq!(shape, [8, 64, 64]);
                let stem = name.strip_suffix(".weight").unwrap();
                let (words, groups) = if nv(name) { (8, 4) } else { (16, 2) };
                tensors.push((
                    name.to_string(),
                    "U32",
                    vec![8, 64, words],
                    vec![0x22; 8 * 64 * words * 4],
                ));
                tensors.push((
                    format!("{stem}.scales"),
                    "U8",
                    vec![8, 64, groups],
                    vec![0x38; 8 * 64 * groups],
                ));
                if nv(name) {
                    let offset = match stem {
                        "model.layers.0.mlp.experts.gate_proj" => 0,
                        "model.layers.0.mlp.experts.up_proj" => 8,
                        "model.layers.0.mlp.experts.down_proj" => 16,
                        "model.layers.1.mlp.experts.gate_proj" => 24,
                        "model.layers.1.mlp.experts.up_proj" => 32,
                        "model.layers.1.mlp.experts.down_proj" => 40,
                        _ => panic!("unexpected projection {stem}"),
                    };
                    tensors.push((
                        format!("{stem}.global_scale"),
                        "F32",
                        vec![8],
                        global_vector(offset),
                    ));
                }
            } else {
                let size = shape.iter().product::<usize>() * 4;
                tensors.push((name.to_string(), "F32", shape, vec![0; size]));
            }
        }
        tensors
    }

    #[test]
    fn a_reopened_affine_shard_cannot_supply_scales_for_a_block_float_graph() {
        let dir = temp_dir("replaced-scale-dtype");
        let path = dir.join("model.safetensors");
        let mut cfg = block_float_config();
        let mut tensors = block_float_tensors(&cfg, |_| false);
        write_shard(&path, &tensors);

        // Stop between the two header reads in probe_packed_bank.
        cfg.set_packed_experts(Some(PackedExpertSpecs::new()));
        let specs = packed_parts_specs(&dir, &cfg).unwrap();
        cfg.set_packed_experts(Some(specs));
        assert_eq!(packed_scale_dtype(&dir, &cfg).unwrap(), QuantScaleDtype::U8);

        // Keep the 8-bit weights. Two U8 scales per row become one F16
        // scale and a matching bias for affine group 64.
        let mut biases = Vec::new();
        for (name, dtype, shape, bytes) in &mut tensors {
            if let Some(stem) = name.strip_suffix(".scales") {
                *dtype = "F16";
                shape[2] = 1;
                biases.push((
                    format!("{stem}.biases"),
                    "F16",
                    shape.clone(),
                    bytes.clone(),
                ));
            }
        }
        tensors.extend(biases);
        write_shard(&path, &tensors);
        let err = packed_scale_dtype(&dir, &cfg).unwrap_err();
        assert!(err.contains("mxfp8") && err.contains("F16"), "{err}");
        let mut fresh = block_float_config();
        let (dtype, specs) = probe_packed_bank(&dir, &mut fresh).unwrap();
        assert_eq!(dtype, QuantScaleDtype::F16);
        assert_eq!(specs.len(), 6);
        assert!(specs.values().all(|s| *s == QuantSpec::affine(8, 64)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn replacing_mxfp8_with_valid_nvfp4_is_rejected_before_upload() {
        use super::super::{ProjectionLayout, upload_weights_with_sink};

        let dir = temp_dir("replaced-block-float");
        let path = dir.join("model.safetensors");
        let base = block_float_config();
        let mut cfg = base.clone();
        let down = "model.layers.0.mlp.experts.down_proj.weight";
        write_shard(&path, &block_float_tensors(&base, |_| false));
        resolve_with_host(&dir, &mut cfg, "cuda", None, HOST).unwrap();

        // Same logical [8, 64, 64], but different packed widths, groups and
        // global-scale ABI. A fresh probe accepts the replacement on its own.
        write_shard(&path, &block_float_tensors(&base, |name| name == down));
        let mut fresh = base;
        resolve_with_host(&dir, &mut fresh, "cuda", None, HOST).unwrap();
        assert!(recorded(&fresh).iter().any(|&(layer, slot, spec)| {
            layer == 0
                && slot == ExpertSlot::Down
                && spec.mode == QuantMode::Nvfp4
                && spec.global_scale
        }));
        let err = upload_weights_with_sink(
            &dir,
            &cfg,
            false,
            ProjectionLayout::OutIn,
            |_, _, _, _, _| panic!("must reject a changed spec before any upload"),
        )
        .unwrap_err();
        for needle in [down, "nvfp4", "global_scale", "expects mxfp8"] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn check_block_float_upload(
        dir: &Path,
        cfg: &RuntimeConfig,
        nv: impl Fn(&str) -> bool,
    ) -> (usize, usize) {
        use super::super::{
            ProjectionLayout, WDT_F32, WDT_U32, WeightBuf, upload_weights_with_sink,
        };

        let specs = cfg.weight_specs();
        // Graph order is gate, up, down per layer. Index by the packed arg,
        // not the sidecar name or the order in which the sink is called.
        let mut globals = vec![None; specs.len()];
        let mut offset = 0;
        for (i, spec) in specs.iter().enumerate() {
            if let Some((name, QuantPart::Packed)) = spec.quant_raw_part() {
                if nv(name) {
                    globals[i + 2] = Some(global_vector(offset));
                }
                offset += 8;
            }
        }
        let mut parts = 0;
        let mut global_vectors = 0;
        upload_weights_with_sink(
            dir,
            cfg,
            false,
            ProjectionLayout::OutIn,
            |i, buf, code, rank, dims| {
                if let Some((name, part)) = specs[i].quant_raw_part() {
                    let WeightBuf::Raw(bytes) = buf else {
                        panic!("{name} was widened")
                    };
                    let (expected, cols) = match part {
                        QuantPart::Packed => (WDT_U32, if nv(name) { 512 } else { 1024 }),
                        QuantPart::Scales => (
                            QuantScaleDtype::U8.weight_dtype_code(),
                            if nv(name) { 256 } else { 128 },
                        ),
                        QuantPart::GlobalScale => {
                            assert!(nv(name), "unexpected {name}");
                            let expected = globals[i].take().expect("unexpected global arg");
                            assert_eq!(bytes.as_slice(), expected.as_slice(), "arg {i}: {name}");
                            global_vectors += 1;
                            (WDT_F32, 1)
                        }
                        QuantPart::Biases => panic!("block-float has no biases"),
                    };
                    assert_eq!((code, rank, dims), (expected, 2, [8, cols, 0, 0]), "{name}");
                    parts += 1;
                }
                Ok(())
            },
        )
        .unwrap();
        assert!(globals.iter().all(Option::is_none));
        (parts, global_vectors)
    }

    #[test]
    fn declared_nvfp4_bank_stays_packed_and_uploads_per_expert_globals() {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("../assets/gpt-oss-mxfp4-tiny/config.json")).unwrap();
        value["quantization"] = serde_json::json!({
            "mode": "nvfp4", "bits": 4, "group_size": 16, "global_scale": true
        });
        let config = Config::from_json_str(&value.to_string()).unwrap();
        let mut cfg = RuntimeConfig::Dense(Box::new(config));
        let tensors = block_float_tensors(&cfg, |_| true);
        let dir = temp_dir("declared-nvfp4");
        write_shard(&dir.join("model.safetensors"), &tensors);

        // No header opt-in. Even when the f32 bank fits, all six projections
        // must stay packed, with one F32 global-scale vector apiece.
        resolve_with_host(&dir, &mut cfg, "cuda", None, HOST).unwrap();
        assert!(is_packed(&cfg));
        assert_eq!(cfg.quant_scale_dtype(), QuantScaleDtype::U8);
        let declared = cfg.quantization().unwrap().packed_spec();
        assert_eq!(declared.mode, QuantMode::Nvfp4);
        assert!(declared.global_scale);
        for (_, _, spec) in recorded(&cfg) {
            assert_eq!(spec, declared);
        }
        assert_eq!(check_block_float_upload(&dir, &cfg, |_| true), (18, 6));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mixed_block_float_bank_probes_and_uploads_the_selected_abi() {
        use super::super::{ProjectionLayout, upload_weights_with_sink};

        let base = block_float_config();
        let nv = |name: &str| name.contains("layers.0.") && !name.contains("down_proj");
        let mut tensors = block_float_tensors(&base, nv);
        let dir = temp_dir("mixed-block-float");
        write_shard(&dir.join("model.safetensors"), &tensors);
        for (device, raw, needle) in [
            ("metal", None, "metal"),
            ("cuda", Some("dequant"), "MLXCEL_XLA_QUANT_EXPERTS=dequant"),
        ] {
            let mut cfg = base.clone();
            let err = resolve_with_host(&dir, &mut cfg, device, raw, HOST).unwrap_err();
            assert!(
                err.contains(needle) && err.contains("packed block-float"),
                "{err}"
            );
            assert!(!is_packed(&cfg));
        }
        let mut cfg = base;
        resolve_with_host(&dir, &mut cfg, "cuda", None, Some(1)).unwrap();
        assert!(is_packed(&cfg));
        assert_eq!(cfg.quant_scale_dtype(), QuantScaleDtype::U8);
        for (layer, slot, spec) in recorded(&cfg) {
            let scaled = layer == 0 && slot != ExpertSlot::Down;
            assert_eq!(spec.global_scale, scaled);
            assert_eq!(
                spec.mode,
                if scaled {
                    QuantMode::Nvfp4
                } else {
                    QuantMode::Mxfp8
                }
            );
        }
        assert_eq!(check_block_float_upload(&dir, &cfg, nv), (14, 2));

        // A bad companion must fail both the probe and the pre-upload check,
        // even on a host where materializing the whole bank would fit.
        let bad = "model.layers.0.mlp.experts.up_proj.global_scale";
        let entry = tensors.iter_mut().find(|t| t.0 == bad).unwrap();
        entry.2 = vec![1];
        entry.3.truncate(4);
        write_shard(&dir.join("model.safetensors"), &tensors);
        let err = upload_weights_with_sink(
            &dir,
            &cfg,
            false,
            ProjectionLayout::OutIn,
            |_, _, _, _, _| panic!("must reject before upload"),
        )
        .unwrap_err();
        assert!(err.contains(bad) && err.contains("shape"), "{err}");
        cfg.set_packed_experts(None);
        let err = resolve_with_host(&dir, &mut cfg, "cuda", None, HOST).unwrap_err();
        assert!(err.contains(bad) && err.contains("shape"), "{err}");
        assert!(!is_packed(&cfg));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An mxfp4 bank stays packed with its uint8 scales where the packed bank
    /// runs, and is dequantized under the host-memory guard elsewhere (issue
    /// #4249).
    #[test]
    fn an_mxfp4_bank_stays_packed_off_metal() {
        use crate::emitter::QuantScaleDtype;
        let (dir, base) = mxfp4_checkpoint("mxfp4-bank", None);
        // The f32 bank would not fit, so a fallback would be refused.
        let small = Some(bank_bytes(&base) - 1);
        for device in ["cuda", "local-task"] {
            let mut cfg = base.clone();
            resolve_with_host(&dir, &mut cfg, device, None, small).unwrap();
            assert!(is_packed(&cfg), "{device}");
            assert_eq!(cfg.quant_scale_dtype(), QuantScaleDtype::U8, "{device}");
        }
        for (device, raw, remedy) in [
            ("metal", None, "serve this checkpoint on the MLX backend"),
            (
                "cuda",
                Some("dequant"),
                "unset MLXCEL_XLA_QUANT_EXPERTS to keep the bank packed",
            ),
        ] {
            let mut cfg = base.clone();
            resolve_with_host(&dir, &mut cfg, device, raw, HOST).unwrap();
            assert!(!is_packed(&cfg), "{device} {raw:?}");
            let err = resolve_with_host(&dir, &mut cfg, device, raw, small).unwrap_err();
            assert!(err.contains(remedy), "{device} {raw:?}: {err}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// One affine expert tensor in an mxfp4 bank keeps the whole bank off the
    /// packed path, by name.
    #[test]
    fn an_mxfp4_bank_with_an_affine_tensor_is_dequantized() {
        let stem = "model.layers.1.mlp.experts.up_proj";
        let (dir, mut cfg) = mxfp4_checkpoint("mxfp4-mixed", Some(stem));
        let bank = bank_bytes(&cfg);
        let err = resolve_with_host(&dir, &mut cfg, "cuda", None, Some(bank - 1)).unwrap_err();
        for needle in [stem, "affine 4-bit", "top-level mxfp4", "or mxfp4"] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        resolve_with_host(&dir, &mut cfg, "cuda", None, Some(bank)).unwrap();
        assert!(!is_packed(&cfg));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An all-mxfp4 bank stays packed under an affine top level too: the tensors
    /// decide the format, not the config.
    #[test]
    fn an_mxfp4_bank_under_an_affine_top_level_stays_packed() {
        let (dir, moe) = mxfp4_checkpoint("mxfp4-affine-top", None);
        let RuntimeConfig::Dense(mut config) = moe else {
            unreachable!()
        };
        config.quantization = Some(QuantConfig::affine(8, 64));
        let mut cfg = RuntimeConfig::Dense(config);
        let host = Some(bank_bytes(&cfg) - 1);
        resolve_with_host(&dir, &mut cfg, "cuda", None, host).unwrap();
        assert!(is_packed(&cfg));
        assert_eq!(cfg.quant_scale_dtype(), QuantScaleDtype::U8);
        for (_, _, spec) in recorded(&cfg) {
            assert_eq!(spec.mode, QuantMode::Mxfp4);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Only an expert bank packs as mxfp4: a dense mxfp4 checkpoint is refused by
    /// name, so `MLXCEL_XLA_QUANT=packed` reports that it dequantizes at load.
    #[test]
    fn a_dense_mxfp4_checkpoint_does_not_pack() {
        let (dir, moe) = mxfp4_checkpoint("mxfp4-dense", None);
        let mut config = Config::llama_3_2_1b();
        config.quantization = moe.quantization();
        config.packed_args = true;
        let cfg = RuntimeConfig::Dense(Box::new(config));
        let err = packed_parts_scale_dtype(&dir, &cfg).unwrap_err();
        assert!(
            err.contains("mxfp4") && err.contains("affine only"),
            "{err}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// An unquantized MoE bank is widened to f32 at load, so it is guarded
    /// whatever the switch or the device says.
    #[test]
    fn an_unfittable_unquantized_bank_is_refused() {
        let missing = Path::new("/nonexistent/llama-4-scout");
        for (device, raw) in [("cuda", None), ("cuda", Some("dequant")), ("metal", None)] {
            let mut cfg = scout(None);
            let err = resolve_with_host(missing, &mut cfg, device, raw, HOST).unwrap_err();
            for needle in ["not quantized", "widened to f32", "382.5 GiB", "121.0 GiB"] {
                assert!(err.contains(needle), "{needle} in {err}");
            }
            resolve_with_host(missing, &mut cfg, device, raw, None).unwrap();
        }
    }

    /// The guard is inert without a host size, so both platforms the engines
    /// run on have to report one (macOS is the only `metal` host).
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn the_host_memory_size_is_known() {
        assert!(host_total_memory_bytes().is_some_and(|bytes| bytes > 1 << 30));
    }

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
                   and the packed path unpacks whole u32 words, and 6-bit values straddle them";
        let host = Some(121u128 << 30);
        let reason = F32BankReason::CannotPack(why.to_string());
        let err = refuse_unfittable_f32_bank(&reason, 550u128 << 30, host).unwrap_err();
        for needle in [
            "affine experts of 1, 2, 4 or 8 bits",
            "experts.down_proj.weight",
            "6-bit",
            "550.0 GiB",
            "121.0 GiB",
        ] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        assert!(refuse_unfittable_f32_bank(&reason, 20u128 << 30, host).is_ok());
        assert!(refuse_unfittable_f32_bank(&reason, 550u128 << 30, None).is_ok());

        // The same export is refused by the same tensor when the packed bank is
        // requested, switched off, or unavailable on the device (issue #4243).
        let stem = "model.layers.1.mlp.experts.down_proj";
        let six_bit = &format!("{stem}.weight");
        let (dir, mut cfg) = dots1_checkpoint("guard-mixed-width", 4, &[(stem, 6, 32)], "F16");
        let bank = bank_bytes(&cfg);
        for (device, raw) in [("cuda", None), ("cuda", Some("dequant")), ("metal", None)] {
            let err = resolve_with_host(&dir, &mut cfg, device, raw, Some(bank - 1)).unwrap_err();
            for needle in [six_bit, "6-bit", "affine experts of 1, 2, 4 or 8 bits"] {
                assert!(err.contains(needle), "{device} {raw:?}: {needle} in {err}");
            }
            resolve_with_host(&dir, &mut cfg, device, raw, Some(bank)).unwrap();
            assert!(!is_packed(&cfg));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A malformed NVFP4 bank of gpt-oss-20b's shape (24 layers, 32 experts, 3
    /// projections of 2880 x 2880) dequantizes to about 71.2 GiB of f32: refused
    /// by name on a 64 GiB host, loaded on a 121 GiB host or when the host size
    /// is unknown (issue #4198; mxfp4 packs since issue #4249).
    #[test]
    fn an_unfittable_nvfp4_bank_is_refused_by_name() {
        let bank: u128 = 24 * 32 * 3 * 2880 * 2880 * 4;
        let reason = F32BankReason::UnpackableMode(QuantSpec {
            mode: QuantMode::Nvfp4,
            bits: 4,
            group_size: 32,
            global_scale: true,
        });
        let err = refuse_unfittable_f32_bank(&reason, bank, Some(64u128 << 30)).unwrap_err();
        for needle in [
            "nvfp4",
            "invalid block-float layout",
            "71.2 GiB",
            "64.0 GiB",
            "MLX backend",
        ] {
            assert!(err.contains(needle), "{needle} in {err}");
        }
        assert!(refuse_unfittable_f32_bank(&reason, bank, Some(121u128 << 30)).is_ok());
        assert!(refuse_unfittable_f32_bank(&reason, bank, None).is_ok());
    }
}
