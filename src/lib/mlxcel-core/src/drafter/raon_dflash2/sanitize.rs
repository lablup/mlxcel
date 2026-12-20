// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Weight inventory of the DFlash2 drafter.
//!
//! The bf16 checkpoint needs no renaming; an MLX affine one (issue #4133)
//! stores each linear as `weight` / `scales` / `biases` planes, checked
//! against the dense shape. Sanitize refuses the vendor NVFP4 copy
//! (`Raon-1-mini-mlx/dflash2/model.safetensors`, keys `w.*` / `q.*`) by
//! name and checks the shape of every tensor the forward reads, so a
//! malformed checkpoint fails here instead of as an MLX shape throw.

use crate::ffi::{self, MlxArray};
use crate::weights::WeightMap;

use super::config::RaonDFlash2Config;

/// Tensors the forward reads, with their expected shapes.
pub fn expected_shapes(config: &RaonDFlash2Config) -> Vec<(String, Vec<i32>)> {
    let h = config.hidden_size as i32;
    let q = (config.num_attention_heads * config.head_dim) as i32;
    let kv = (config.num_key_value_heads * config.head_dim) as i32;
    let hd = config.head_dim as i32;
    let inter = config.intermediate_size as i32;
    let taps = config.conv_taps as i32;
    let coef = 2 * taps * config.conv_groups() as i32;
    let rank = config.selector_rank as i32;
    let vocab = config.vocab_size as i32;
    let mut out = vec![
        (
            "fc.weight".to_string(),
            vec![h, config.target_feature_size as i32],
        ),
        ("hidden_norm.weight".to_string(), vec![h]),
        ("norm.weight".to_string(), vec![h]),
        (
            "candidate_selector.hidden_projection.weight".to_string(),
            vec![rank, h],
        ),
        (
            "candidate_selector.predecessor_codebook".to_string(),
            vec![vocab, rank],
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            vec![vocab, rank],
        ),
    ];
    for i in 0..config.num_hidden_layers {
        let p = format!("layers.{i}");
        let mut push = |leaf: &str, shape: Vec<i32>| out.push((format!("{p}.{leaf}"), shape));
        push("input_layernorm.weight", vec![h]);
        push("post_attention_layernorm.weight", vec![h]);
        push("self_attn.q_proj.weight", vec![q, h]);
        push("self_attn.k_proj.weight", vec![kv, h]);
        push("self_attn.v_proj.weight", vec![kv, h]);
        push("self_attn.o_proj.weight", vec![h, q]);
        push("self_attn.q_norm.weight", vec![hd]);
        push("self_attn.k_norm.weight", vec![hd]);
        push("mlp.gate_proj.weight", vec![inter, h]);
        push("mlp.up_proj.weight", vec![inter, h]);
        push("mlp.down_proj.weight", vec![h, inter]);
        for conv in ["attention_conv", "mlp_conv"] {
            push(&format!("{conv}.base_kernel"), vec![2, taps, h]);
            push(&format!("{conv}.kernel_projection.weight"), vec![coef, h]);
        }
    }
    out
}

/// Whether `key` (a `.weight` of [`expected_shapes`]) is a linear the forward
/// runs through `UnifiedLinear`, which a quantized checkpoint may store as
/// affine planes. The norms, the base kernels and the selector codebooks are
/// read dense.
fn is_linear_weight(key: &str) -> bool {
    key.ends_with("_proj.weight") || key == "fc.weight" || key.ends_with("_projection.weight")
}

/// Refuse a tensor MLX cannot compute with: the forward feeds every dense
/// tensor and every affine scale or bias plane to a float op, and an integer
/// or float64 one throws inside MLX, which aborts the process across the cxx
/// bridge.
fn check_float(key: &str, tensor: &MlxArray) -> Result<(), String> {
    let kind = ffi::array_dtype(tensor);
    if crate::dtype::is_float(kind) {
        return Ok(());
    }
    Err(format!(
        "Raon DFlash2: {key} has dtype {}, which is not float16, bfloat16 or float32",
        crate::dtype::name(kind)
    ))
}

/// The optional planes `UnifiedLinear` picks up beside a linear's weight:
/// an output `bias` must be one float per output row, and the NVFP4
/// `global_scale` sidecar, which no DFlash2 checkpoint ships, is refused
/// rather than multiplied in at whatever shape it has.
fn check_linear_extras(weights: &WeightMap, prefix: &str, out: i32) -> Result<(), String> {
    let bias_key = format!("{prefix}.bias");
    if let Some(bias) = weights.get(&bias_key) {
        let got = ffi::array_shape(bias);
        if got != [out] {
            return Err(format!(
                "Raon DFlash2: {bias_key} has shape {got:?}, expected [{out}]"
            ));
        }
        check_float(&bias_key, bias)?;
    }
    let scale_key = format!("{prefix}.global_scale");
    if weights.contains_key(&scale_key) {
        return Err(format!(
            "Raon DFlash2: {scale_key} is an NVFP4 global scale, which DFlash2 checkpoints do \
             not use"
        ));
    }
    Ok(())
}

/// Check one tensor against its dense `shape`: as stored for a dense tensor,
/// or as affine planes (`weight` packed to `in * bits / 32` u32 columns,
/// `scales` and `biases` one column per group) for a quantized linear. The
/// dtypes are checked too, since a float plane where MLX wants `uint32`, or
/// integer scales, throws at the first forward instead of failing the load.
fn check_tensor(
    weights: &WeightMap,
    key: &str,
    shape: &[i32],
    config: &RaonDFlash2Config,
) -> Result<(), String> {
    let w = weights
        .get(key)
        .ok_or_else(|| format!("Raon DFlash2: missing weight {key}"))?;
    let got = ffi::array_shape(w);
    let prefix = key.strip_suffix(".weight").unwrap_or(key);
    let linear = is_linear_weight(key);
    if linear {
        check_linear_extras(weights, prefix, shape[0])?;
    }
    let scales_key = format!("{prefix}.scales");
    let Some(scales) = weights.get(&scales_key) else {
        if got != shape {
            return Err(format!(
                "Raon DFlash2: {key} has shape {got:?}, expected {shape:?}"
            ));
        }
        return check_float(key, w);
    };
    if !linear {
        return Err(format!(
            "Raon DFlash2: {key} is stored quantized ({scales_key}), but the forward reads it \
             dense"
        ));
    }
    let q = config.weight_quant.ok_or_else(|| {
        format!(
            "Raon DFlash2: {key} is stored quantized ({scales_key}), but config.json declares \
             no quantization"
        )
    })?;
    // In i64: `target_feature_size` may be close to i32::MAX, and the packed
    // width is that times up to 8 bits before the division.
    let (out, inp) = (shape[0], i64::from(shape[1]));
    let bits = i64::from(q.bits);
    let group = i64::from(q.group_size);
    let fits = group > 0 && inp % group == 0 && (inp * bits) % 32 == 0;
    let packed = i32::try_from(inp * bits / 32).unwrap_or(-1);
    let groups = if group > 0 {
        i32::try_from(inp / group).unwrap_or(-1)
    } else {
        -1
    };
    let want_w = [out, packed];
    let want_s = [out, groups];
    let got_s = ffi::array_shape(scales);
    let biases_key = format!("{prefix}.biases");
    let biases = weights.get(&biases_key);
    let got_b = biases.map(|b| ffi::array_shape(b));
    if !fits || got != want_w || got_s != want_s || got_b.as_deref() != Some(&want_s[..]) {
        return Err(format!(
            "Raon DFlash2: quantized {prefix} (dense {shape:?}, {} bits, group {}) has weight \
             {got:?}, scales {got_s:?} and biases {got_b:?}; expected weight {want_w:?} and \
             scales and biases {want_s:?}",
            q.bits, q.group_size
        ));
    }
    let kind = ffi::array_dtype(w);
    if kind != crate::dtype::UINT32 {
        return Err(format!(
            "Raon DFlash2: quantized {key} has dtype {}, but a packed weight is uint32",
            crate::dtype::name(kind)
        ));
    }
    check_float(&scales_key, scales)?;
    if let Some(biases) = biases {
        check_float(&biases_key, biases)?;
        if ffi::array_dtype(biases) != ffi::array_dtype(scales) {
            return Err(format!(
                "Raon DFlash2: {scales_key} and {biases_key} have different dtypes ({} and {})",
                crate::dtype::name(ffi::array_dtype(scales)),
                crate::dtype::name(ffi::array_dtype(biases))
            ));
        }
    }
    Ok(())
}

/// Refuse the vendor NVFP4 format and check every tensor's shape.
///
/// # Errors
/// Returns a message naming the first missing or misshapen tensor.
pub fn sanitize_weights(weights: &mut WeightMap, config: &RaonDFlash2Config) -> Result<(), String> {
    if weights
        .keys()
        .any(|k| k.starts_with("w.") || k.starts_with("q.") || k.starts_with("head."))
    {
        return Err(
            "Raon DFlash2: this is the vendor NVFP4 drafter bundled with Raon-1-mini-mlx \
             (keys w.* / q.* with fmt.* metadata), which mlxcel does not load; download \
             KRAFTON/Raon-1-mini-dflash2 (bf16) instead"
                .to_string(),
        );
    }
    for (key, shape) in expected_shapes(config) {
        check_tensor(weights, &key, &shape, config)?;
    }
    Ok(())
}
