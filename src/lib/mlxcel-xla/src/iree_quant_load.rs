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
//! block-float decoder for that spec. [`packed_parts_match_top_level`] keeps
//! the packed in-graph paths, which run only the top-level affine pair, off
//! any tensor whose own spec differs.

use std::collections::HashMap;
use std::path::Path;

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use super::{RuntimeConfig, checkpoint_candidate_shards, language_model_tensor_name};
use crate::emitter::{QuantConfig, WeightScheme, check_global_scale};
use crate::weights::{
    QuantPart, WeightSpec, dequantize_affine, dequantize_affine_bf16_sequential,
    dequantize_affine_f32, dequantize_affine_stacked, f32_le_to_f32,
};
use crate::weights_block_float::{dequantize_block_float, dequantize_block_float_stacked};

/// The safetensors dtype name [`QuantPlan::for_tensor`] reads.
fn dtype_name(dtype: Dtype) -> String {
    format!("{dtype:?}")
}

/// Resolve the packed weight `{prefix}.weight` (`t`) in `st` to its spec.
fn resolve(
    quant: &QuantConfig,
    st: &SafeTensors<'_>,
    prefix: &str,
    t: &TensorView<'_>,
) -> Result<QuantSpec, String> {
    let scales_name = format!("{prefix}.scales");
    let scales = st
        .tensor(&scales_name)
        .map_err(|e| format!("{scales_name} (for {prefix}.weight): {e}"))?;
    let has_biases = st.tensor(&format!("{prefix}.biases")).is_ok();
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
        st.tensor(&format!("{prefix}.global_scale")).is_ok(),
    )?;
    Ok(spec)
}

/// The NVFP4 global scales of `{prefix}`: one per expert of a stacked bank, or
/// one for a dense plane.
fn global_scales(st: &SafeTensors<'_>, prefix: &str) -> Result<Vec<f32>, String> {
    let name = format!("{prefix}.global_scale");
    let t = st.tensor(&name).map_err(|e| format!("{name}: {e}"))?;
    if t.dtype() != Dtype::F32 {
        return Err(format!("{name} is {:?}, expected F32", t.dtype()));
    }
    Ok(f32_le_to_f32(t.data()))
}

/// Dequantize the packed `U32` weight `t` (checkpoint name `checkpoint_name`,
/// canonical `name`) to f32, returning the values and the unpacked shape.
pub(super) fn dequantize_packed(
    cfg: &RuntimeConfig,
    st: &SafeTensors<'_>,
    name: &str,
    checkpoint_name: &str,
    t: &TensorView<'_>,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let quant = cfg.quantization().ok_or_else(|| {
        format!("weight {name} is U32 (quantized) but config.json has no `quantization`")
    })?;
    let prefix = checkpoint_name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("quantized weight {checkpoint_name} does not end in `.weight`"))?;
    let spec = resolve(&quant, st, prefix, t).map_err(|e| format!("dequantize {name}: {e}"))?;
    let scales = st
        .tensor(&format!("{prefix}.scales"))
        .map_err(|e| format!("{prefix}.scales: {e}"))?;
    let shape = t.shape();
    if !matches!(shape.len(), 2 | 3) {
        return Err(format!(
            "quantized weight {name} rank {} not in {{2, 3}}",
            shape.len()
        ));
    }
    let gemma3n = matches!(cfg, RuntimeConfig::Gemma3n(_));
    match spec.mode {
        QuantMode::Affine => dequantize_affine_tensor(cfg, st, name, prefix, t, &scales, spec),
        QuantMode::Mxfp4 | QuantMode::Nvfp4 if !gemma3n => {
            let globals = if spec.global_scale {
                Some(global_scales(st, prefix)?)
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

fn dequantize_affine_tensor(
    cfg: &RuntimeConfig,
    st: &SafeTensors<'_>,
    name: &str,
    prefix: &str,
    t: &TensorView<'_>,
    scales: &TensorView<'_>,
    spec: QuantSpec,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let biases_name = format!("{prefix}.biases");
    let biases = st
        .tensor(&biases_name)
        .map_err(|e| format!("{biases_name} (for {name}): {e}"))?;
    let sb_dtype = match (scales.dtype(), biases.dtype()) {
        (Dtype::F16, Dtype::F16) => Dtype::F16,
        (Dtype::BF16, Dtype::BF16) => Dtype::BF16,
        (Dtype::F32, Dtype::F32)
            if matches!(
                cfg,
                RuntimeConfig::Dense(config) if config.weight_scheme == WeightScheme::Molmo2
            ) =>
        {
            Dtype::F32
        }
        (s, b) => {
            return Err(format!(
                "{prefix} scales/biases dtype {s:?}/{b:?}, expected a matching F16/BF16 pair or Molmo2 F32 pair"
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
        let d = dequantize_affine_stacked(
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

/// Refuse the packed in-graph paths when a tensor they would keep packed has
/// a spec other than the top-level affine pair they run (a 6-bit override in
/// a 4-bit export, an mxfp4 expert bank): the caller then dequantizes at load.
pub(super) fn packed_parts_match_top_level(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<(), String> {
    let Some(quant) = cfg.quantization() else {
        return Ok(());
    };
    if !quant.is_affine() {
        return Err(format!(
            "the top-level quantization is {}, and the packed path runs affine only",
            quant.mode()
        ));
    }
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
    if packed.is_empty() {
        return Ok(());
    }
    let single = model_dir.join("model.safetensors");
    let shards = if single.exists() {
        vec![single]
    } else {
        checkpoint_candidate_shards(model_dir)?
    };
    let mut header: HashMap<String, (String, Vec<usize>)> = HashMap::new();
    for shard in shards {
        let file = std::fs::File::open(&shard)
            .map_err(|error| format!("open {}: {error}", shard.display()))?;
        // Safety: the header is read-only for the lifetime of this scan.
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|error| format!("mmap {}: {error}", shard.display()))?;
        let tensors = SafeTensors::deserialize(&mmap)
            .map_err(|error| format!("parse {}: {error}", shard.display()))?;
        for (tensor, view) in tensors.tensors() {
            header.insert(tensor, (dtype_name(view.dtype()), view.shape().to_vec()));
        }
    }
    let top = quant.top_affine();
    for name in &packed {
        let wrapped = language_model_tensor_name(name);
        let Some((checkpoint, (_, shape))) = [name.as_str(), wrapped.as_str()]
            .into_iter()
            .find_map(|n| header.get(n).map(|t| (n, t)))
        else {
            continue;
        };
        let Some(prefix) = checkpoint.strip_suffix(".weight") else {
            continue;
        };
        let spec = crate::emitter::resolve_header_tensor(quant.plan(), &header, prefix, shape)?;
        if spec != top {
            return Err(format!(
                "{checkpoint} is {spec}, but the packed path runs the top-level {top}"
            ));
        }
    }
    Ok(())
}
