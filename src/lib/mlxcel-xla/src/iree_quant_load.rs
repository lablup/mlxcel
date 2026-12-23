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

//! Loader side of the shared quantization descriptor (issue #4193).
//!
//! Every packed `U32` weight the IREE loader widens goes through
//! [`dequantize_packed`]: the tensor is resolved to its own
//! [`QuantSpec`] by the config's [`QuantPlan`](mlxcel_model_spec::quant::QuantPlan)
//! from its header (so a mixed-bit export gets each tensor's bits and a
//! gpt-oss-style export its per-module mode), then decoded with the affine or
//! block-float decoder for that spec. [`resolve_packed_specs`] resolves the
//! tensors the packed in-graph paths would keep packed the same way: an expert
//! bank runs each projection's own spec (issue #4298), the other packed tensors
//! only the top-level one.
//!
//! The tensor and its companions (`.scales`, `.biases`, `.global_scale`) are
//! read by name through the checkpoint's cross-shard index, not from the
//! weight's own shard, and a stacked expert bank stored one tensor per expert
//! is restacked first (issue #4191). The header check resolves names the same
//! way, over the same shard set.

use std::collections::HashSet;
use std::path::Path;

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};
use safetensors::Dtype;

use super::{RuntimeConfig, checkpoint_shard_paths};
use crate::checkpoint_shards::{Shards, TensorRef};
use crate::emitter::{
    ExpertSlot, PackedExpertSpecs, QuantConfig, check_global_scale, check_packed_spec,
};
use crate::weights::{
    QuantPart, dequantize_affine, dequantize_affine_bf16_sequential, dequantize_affine_f32,
    dequantize_affine_stacked, f32_le_to_f32, moe_projection_names,
};
use crate::weights_block_float::{dequantize_block_float, dequantize_block_float_stacked};

/// The safetensors dtype name [`QuantPlan::for_tensor`] reads.
fn dtype_name(dtype: Dtype) -> String {
    format!("{dtype:?}")
}

/// Resolve the packed weight `{prefix}.weight` (`t`) to its spec, with its
/// `scales` already read.
fn resolve(
    quant: &QuantConfig,
    shards: &Shards<'_>,
    experts: Option<usize>,
    prefix: &str,
    t: &TensorRef<'_>,
    scales: &TensorRef<'_>,
) -> Result<QuantSpec, String> {
    let has_biases = shards.resolves(&format!("{prefix}.biases"), experts)?;
    let spec = quant.plan().for_tensor(
        &format!("{prefix}.weight"),
        t.shape(),
        scales.shape(),
        &dtype_name(scales.dtype()),
        has_biases,
    )?;
    check_global_scale(
        prefix,
        spec,
        shards.resolves(&format!("{prefix}.global_scale"), experts)?,
    )?;
    Ok(spec)
}

/// The NVFP4 global scales of `{prefix}`: one per expert of a stacked bank, or
/// one for a dense plane.
fn global_scales(
    shards: &Shards<'_>,
    experts: Option<usize>,
    prefix: &str,
) -> Result<Vec<f32>, String> {
    let name = format!("{prefix}.global_scale");
    let t = shards
        .tensor_or_restack(&name, experts)
        .map_err(|e| format!("{name}: {e}"))?;
    if t.dtype() != Dtype::F32 {
        return Err(format!("{name} is {:?}, expected F32", t.dtype()));
    }
    Ok(f32_le_to_f32(t.data()))
}

/// Dequantize the packed `U32` weight `t` (checkpoint name `checkpoint_name`,
/// canonical `name`) to f32, returning the values and the unpacked shape.
/// Companions resolve through `shards` like the weight did, restacked across
/// `experts` when the checkpoint stores experts one tensor each.
pub(super) fn dequantize_packed(
    cfg: &RuntimeConfig,
    shards: &Shards<'_>,
    experts: Option<usize>,
    name: &str,
    checkpoint_name: &str,
    t: &TensorRef<'_>,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let quant = cfg.quantization().ok_or_else(|| {
        format!("weight {name} is U32 (quantized) but config.json has no `quantization`")
    })?;
    let prefix = checkpoint_name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("quantized weight {checkpoint_name} does not end in `.weight`"))?;
    let scales_name = format!("{prefix}.scales");
    let scales = shards
        .tensor_or_restack(&scales_name, experts)
        .map_err(|e| format!("{scales_name} (for {name}): {e}"))?;
    let spec = resolve(&quant, shards, experts, prefix, t, &scales)
        .map_err(|e| format!("dequantize {name}: {e}"))?;
    let shape = t.shape();
    if !matches!(shape.len(), 2 | 3) {
        return Err(format!(
            "quantized weight {name} rank {} not in {{2, 3}}",
            shape.len()
        ));
    }
    let gemma3n = matches!(cfg, RuntimeConfig::Gemma3n(_));
    match spec.mode {
        QuantMode::Affine => {
            dequantize_affine_tensor(cfg, shards, experts, name, prefix, t, &scales, spec)
        }
        QuantMode::Mxfp4 | QuantMode::Nvfp4 if !gemma3n => {
            let globals = if spec.global_scale {
                Some(global_scales(shards, experts, prefix)?)
            } else {
                None
            };
            let in_packed = shape[shape.len() - 1];
            let in_ = in_packed * 8;
            if shape.len() == 2 {
                let global = match globals.as_deref() {
                    None => None,
                    Some([g]) => Some(*g),
                    Some(other) => {
                        return Err(format!(
                            "{prefix}.global_scale has {} values; a dense plane takes one",
                            other.len()
                        ));
                    }
                };
                let d = dequantize_block_float(
                    t.data(),
                    scales.data(),
                    shape[0],
                    in_packed,
                    spec,
                    global,
                )
                .map_err(|e| format!("dequantize {name}: {e}"))?;
                Ok((d, vec![shape[0], in_]))
            } else {
                let (experts, out) = (shape[0], shape[1]);
                let d = dequantize_block_float_stacked(
                    t.data(),
                    scales.data(),
                    experts,
                    out,
                    in_packed,
                    spec,
                    globals.as_deref(),
                )
                .map_err(|e| format!("dequantize stacked {name}: {e}"))?;
                Ok((d, vec![experts, out, in_]))
            }
        }
        _ => Err(format!(
            "dequantize {name}: {spec} is not supported on the OpenXLA backend{}",
            if gemma3n { " for Gemma3n" } else { "" }
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize_affine_tensor(
    cfg: &RuntimeConfig,
    shards: &Shards<'_>,
    experts: Option<usize>,
    name: &str,
    prefix: &str,
    t: &TensorRef<'_>,
    scales: &TensorRef<'_>,
    spec: QuantSpec,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let biases_name = format!("{prefix}.biases");
    let biases = shards
        .tensor_or_restack(&biases_name, experts)
        .map_err(|e| format!("{biases_name} (for {name}): {e}"))?;
    let sb_dtype = match (scales.dtype(), biases.dtype()) {
        (Dtype::F16, Dtype::F16) => Dtype::F16,
        (Dtype::BF16, Dtype::BF16) => Dtype::BF16,
        // F32 metadata is exact to widen; Molmo2's 8-bit and the LFM2 /
        // LFM2-MoE conversions store it (issue #4200).
        (Dtype::F32, Dtype::F32) if !matches!(cfg, RuntimeConfig::Gemma3n(_)) => Dtype::F32,
        (s, b) => {
            return Err(format!(
                "{prefix} scales/biases dtype {s:?}/{b:?}, expected a matching F16, BF16 or F32 pair"
            ));
        }
    };
    let (bits, group_size) = (spec.bits, spec.group_size);
    let shape = t.shape();
    let in_packed = shape[shape.len() - 1];
    let in_ = crate::weights::affine_in_dim(in_packed, bits)
        .map_err(|e| format!("dequantize {name}: {e}"))?;
    if shape.len() == 3 {
        let (experts, out) = (shape[0], shape[1]);
        let d = if sb_dtype == Dtype::F32 {
            crate::weights::dequantize_affine_stacked_f32(
                t.data(),
                scales.data(),
                biases.data(),
                experts,
                out,
                in_packed,
                bits,
                group_size,
            )
        } else {
            dequantize_affine_stacked(
                t.data(),
                scales.data(),
                biases.data(),
                experts,
                out,
                in_packed,
                bits,
                group_size,
                sb_dtype == Dtype::BF16,
            )
        }
        .map_err(|e| format!("dequantize stacked {name}: {e}"))?;
        return Ok((d, vec![experts, out, in_]));
    }
    let out = shape[0];
    let d = if matches!(cfg, RuntimeConfig::Gemma3n(_)) {
        if sb_dtype != Dtype::BF16 {
            return Err(format!(
                "{prefix} uses F16 affine scales/biases, but Gemma3n requires BF16 affine metadata"
            ));
        }
        dequantize_affine_bf16_sequential(
            t.data(),
            scales.data(),
            biases.data(),
            out,
            in_packed,
            bits,
            group_size,
        )
    } else if sb_dtype == Dtype::F32 {
        dequantize_affine_f32(
            t.data(),
            scales.data(),
            biases.data(),
            out,
            in_packed,
            bits,
            group_size,
        )
    } else {
        dequantize_affine(
            t.data(),
            scales.data(),
            biases.data(),
            out,
            in_packed,
            bits,
            group_size,
            sb_dtype == Dtype::BF16,
        )
    }
    .map_err(|e| format!("dequantize {name}: {e}"))?;
    Ok((d, vec![out, in_]))
}

/// The input width of the expert projection in `slot`, as the graph sizes it.
fn expert_input_width(config: &crate::emitter::Config, slot: ExpertSlot) -> Option<usize> {
    let moe = config.moe.as_ref()?;
    match slot {
        ExpertSlot::Down => Some(moe.intermediate),
        ExpertSlot::SharedDown => moe.shared.map(|shared| shared.intermediate),
        _ => Some(config.hidden),
    }
}

/// Resolve every tensor `cfg` declares packed from the checkpoint's headers, or
/// say by name why the packed in-graph paths cannot run one: the caller then
/// dequantizes at load.
///
/// Returns the spec of each packed expert projection (issue #4298; empty when
/// the bank is not declared packed), which the graph runs per projection. The
/// bank may mix affine widths and groups, but not affine with mxfp4, because
/// one scale dtype serves every packed part. Every other packed tensor (a
/// projection, the per-layer embedding table) runs the top-level spec, so it
/// must have it. Only an expert bank packs under a non-affine top level
/// (`Config::supports_packed_experts`).
pub(super) fn resolve_packed_specs(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<PackedExpertSpecs, String> {
    let mut specs = PackedExpertSpecs::new();
    let Some(quant) = cfg.quantization() else {
        return Ok(specs);
    };
    // Only an expert bank runs mxfp4; the projections and the per-layer table
    // of a dense mxfp4 checkpoint are affine-only.
    let packs_bank =
        matches!(cfg, RuntimeConfig::Dense(config) if config.supports_packed_experts());
    if !quant.is_affine() && !packs_bank {
        return Err(format!(
            "the top-level quantization is {}, and the packed path runs affine only, or mxfp4 \
             for a MoE expert bank",
            quant.mode()
        ));
    }
    let bank: Vec<(usize, ExpertSlot, String)> = match cfg {
        RuntimeConfig::Dense(config) if config.packed_expert_bank() => (0..config.n_layers)
            .flat_map(|layer| {
                moe_projection_names(config, layer)
                    .into_iter()
                    .map(move |(slot, name)| (layer, slot, name))
            })
            .collect(),
        _ => Vec::new(),
    };
    let bank_names: HashSet<&str> = bank.iter().map(|(_, _, name)| name.as_str()).collect();
    let others: Vec<String> = cfg
        .weight_specs()
        .into_iter()
        .filter_map(|spec| match spec.quant_raw_part() {
            Some((name, QuantPart::Packed)) if !bank_names.contains(name) => Some(name.to_string()),
            _ => None,
        })
        .collect();
    if bank.is_empty() && others.is_empty() {
        return Ok(specs);
    }
    // The shard set and name resolution the dtype probes and the upload use
    // (#4191): a wrapper root, a `language_model.` prefix, or per-expert
    // tensors restacked into the bank, with companions from any shard.
    let header = crate::emitter::checkpoint_header(checkpoint_shard_paths(model_dir, &[])?)?;
    let (root, experts) = match cfg {
        RuntimeConfig::Dense(config) => (
            crate::checkpoint_root::CheckpointRoot::resolve(config.weight_scheme, &|n| {
                header.contains_key(n)
            })
            .unwrap_or(crate::checkpoint_root::CheckpointRoot::IDENTITY),
            config.moe.as_ref().map(|moe| moe.n_experts),
        ),
        RuntimeConfig::Gemma3n(_) => (crate::checkpoint_root::CheckpointRoot::IDENTITY, None),
    };
    // The checkpoint name, spec and packed `u32` columns of a packed tensor;
    // `None` when it is absent.
    let resolve = |name: &str| -> Result<Option<(String, QuantSpec, usize)>, String> {
        let Some((checkpoint, (_, shape))) =
            crate::emitter::header_checkpoint_tensor(&header, root, name, experts)?
        else {
            return Ok(None);
        };
        let Some(prefix) = checkpoint.strip_suffix(".weight") else {
            return Ok(None);
        };
        let spec =
            crate::emitter::resolve_header_tensor(quant.plan(), &header, prefix, &shape, experts)?;
        let cols = shape.last().copied().unwrap_or(0);
        Ok(Some((checkpoint, spec, cols)))
    };
    let top = quant.packed_spec();
    if !others.is_empty() {
        check_packed_spec(top)?;
    }
    for name in &others {
        if let Some((checkpoint, spec, _)) = resolve(name)?
            && spec != top
        {
            return Err(format!(
                "{checkpoint} is {spec}, but the packed path runs the top-level {top}"
            ));
        }
    }
    // One tensor of each kind, to name when the bank mixes affine and mxfp4.
    let (mut top_mode, mut other_mode) = (false, None);
    for (layer, slot, name) in &bank {
        // `resolve_packed_parts` has already required every packed tensor to be
        // stored packed, so an absent one cannot leave the bank half recorded.
        let Some((checkpoint, spec, cols)) = resolve(name)? else {
            continue;
        };
        check_packed_spec(spec).map_err(|why| format!("{checkpoint} is {spec}, and {why}"))?;
        // The graph sizes the packed parts from the config's width, so a tensor
        // of another width must not reach it.
        if let RuntimeConfig::Dense(config) = cfg
            && let Some(width) = expert_input_width(config, *slot)
            && (cols.checked_mul(32) != width.checked_mul(spec.bits)
                || !width.is_multiple_of(spec.group_size))
        {
            return Err(format!(
                "{checkpoint} is {spec} with {cols} packed columns, which is not the input width \
                 {width} config.json implies"
            ));
        }
        if spec.mode == top.mode {
            top_mode = true;
        } else if other_mode.is_none() {
            other_mode = Some(format!("{checkpoint} is {spec}"));
        }
        specs.insert((*layer, *slot), spec);
    }
    match other_mode {
        Some(tensor) if top_mode => Err(format!(
            "{tensor}, but the bank also has expert tensors in the top-level {}, and one bank \
             cannot mix the two",
            top.mode
        )),
        _ => Ok(specs),
    }
}
