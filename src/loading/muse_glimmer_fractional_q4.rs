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

//! The Muse Glimmer 1.5 INT4 release (`meta-models/Muse-Glimmer-1.5-30B-INT4`,
//! issue #4129).
//!
//! The release declares `quantization_config.quant_method: "fractional_q4"`
//! and ships every text linear and the embedding as packed codes
//! (`weight_packed`, uint8, low nibble = even column) with an FP16
//! `weight_scale` and fractional zero point `weight_offset` per 256 weights,
//! dequantized as `(q + offset) * scale`. That is MLX's affine 4-bit layout:
//! the uint8 pairs read as little-endian uint32 are MLX's packing, and
//! `scale * q + offset * scale` is its `scale * q + bias`. MLX runs groups of
//! at most 128, so each 256-wide scale and bias repeats over two 128-wide
//! groups, keeping the trained grid (the release's own guidance for other
//! 4-bit formats). Scales and biases are FP32: `offset * scale` of two FP16
//! values is exact in FP32, and so is `q * scale + bias`, whose exact value
//! is the trained BF16 weight, so the dequantized weights are bit-exact.
//!
//! The runtime numerics (INT8 activations, the global layers' 4-bit K/V round
//! trip, FP32 norm gains and SwiGLU) come from the release's required
//! `qat_quantization_spec.json`, checked here the way the reference converter
//! (`loaders/convert_hf_checkpoint.py` at ExecuTorch 3c0b0e2a0c) checks it.

use anyhow::{Result, anyhow, bail};
use mlxcel_core::dtype::{FLOAT16, FLOAT32, UINT8, UINT32};
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};
use std::path::Path;

use crate::models::muse_glimmer_numerics::MuseNumerics;

pub(crate) const QAT_SPEC_FILE: &str = "qat_quantization_spec.json";
const QAT_SPEC_VERSION: &str = "muse_glimmer_1_5_qat_spec_v1";
const FRACTIONAL_Q4: &str = "fractional_q4";
/// The release's weight group size along K.
const PACKED_GROUP_SIZE: i32 = 256;
/// The MLX group size the packed weights load at.
pub(crate) const MLX_GROUP_SIZE: i32 = 128;

const PACKED_SUFFIX: &str = ".weight_packed";
const SCALE_SUFFIX: &str = ".weight_scale";
const OFFSET_SUFFIX: &str = ".weight_offset";

/// Whether a Muse Glimmer config declares the 1.5 packed `fractional_q4`
/// release, at the root or in `text_config`.
pub(crate) fn declares_fractional_q4(config: &Value) -> bool {
    let declares = |node: &Value| {
        ["quantization_config", "quantization"].iter().any(|key| {
            node.get(key)
                .and_then(|q| q.get("quant_method"))
                .and_then(Value::as_str)
                == Some(FRACTIONAL_Q4)
        })
    };
    declares(config) || config.get("text_config").is_some_and(declares)
}

/// Whether `model_path/config.json` declares the Glimmer 1.5 packed release.
/// An unreadable or unparsable config is not 1.5.
pub(crate) fn is_glimmer_15_dir(model_path: &Path) -> bool {
    mlxcel_core::weights::read_regular_file_bounded(
        &model_path.join("config.json"),
        mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
    )
    .ok()
    .map(|raw| crate::models::sanitize_config_json(&raw))
    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    .is_some_and(|config| declares_fractional_q4(&config))
}

/// Check a 1.5 `fractional_q4` config and its QAT spec, rewrite the
/// quantization contract to the MLX affine layout the converted weights load
/// at, and return the 1.5 numerics. `None` for any other checkpoint, whose
/// config is left untouched.
pub(crate) fn prepare_glimmer_15_config(
    model_path: &Path,
    config: &mut Value,
) -> Result<Option<MuseNumerics>> {
    if !declares_fractional_q4(config) {
        return Ok(None);
    }
    let text = config.get("text_config").unwrap_or(config).clone();
    check_packed_quantization(config)?;
    let spec_path = model_path.join(QAT_SPEC_FILE);
    let raw = mlxcel_core::weights::read_regular_file_bounded(
        &spec_path,
        mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
    )
    .map_err(|err| {
        anyhow!(
            "Muse Glimmer 1.5 fractional_q4 checkpoint {} has no readable {QAT_SPEC_FILE} \
             ({err}); its runtime numerics (INT8 activations, the global layers' 4-bit K/V) \
             are defined there. Download the complete meta-models/Muse-Glimmer-1.5-30B-INT4 \
             repository",
            model_path.display()
        )
    })?;
    let spec: Value = serde_json::from_str(&raw)
        .map_err(|err| anyhow!("Failed to parse {}: {err}", spec_path.display()))?;
    let kv_group_size = check_qat_spec(&spec, &text)?;
    let residual_fp32 = match text.get("residual_fp32") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(other) => bail!("Muse Glimmer residual_fp32 must be a boolean, got {other}"),
    };

    let affine = json!({"group_size": MLX_GROUP_SIZE, "bits": 4, "mode": "affine"});
    let root = config
        .as_object_mut()
        .ok_or_else(|| anyhow!("Muse Glimmer config.json must be a JSON object"))?;
    root.remove("quantization");
    root.insert("quantization_config".to_string(), affine);
    if let Some(text_config) = root.get_mut("text_config").and_then(Value::as_object_mut) {
        text_config.remove("quantization");
        text_config.remove("quantization_config");
    }
    Ok(Some(MuseNumerics::glimmer_1_5(
        kv_group_size,
        residual_fp32,
    )))
}

pub(crate) fn check_packed_quantization(config: &Value) -> Result<()> {
    let quant = ["quantization_config", "quantization"]
        .iter()
        .filter_map(|key| config.get(key))
        .chain(
            config
                .get("text_config")
                .into_iter()
                .flat_map(|t| ["quantization_config", "quantization"].map(|k| t.get(k)))
                .flatten(),
        )
        .find(|q| q.get("quant_method").and_then(Value::as_str) == Some(FRACTIONAL_Q4))
        .ok_or_else(|| anyhow!("Muse Glimmer config declares no fractional_q4 quantization"))?;
    let bits = quant.get("bits").and_then(Value::as_i64);
    let group_size = quant.get("group_size").and_then(Value::as_i64);
    if bits != Some(4) || group_size != Some(i64::from(PACKED_GROUP_SIZE)) {
        bail!(
            "Muse Glimmer fractional_q4 supports the 1.5 release's packed 4-bit weights in \
             groups of {PACKED_GROUP_SIZE}; config.json declares bits {bits:?} and group_size \
             {group_size:?}"
        );
    }
    if let Some(format) = quant.get("format").and_then(Value::as_str)
        && format != "packed"
    {
        bail!("Muse Glimmer fractional_q4 supports format \"packed\" only, got {format:?}");
    }
    Ok(())
}

/// The global (full-attention) layer indices of a text config.
fn global_layers(text: &Value) -> Result<Vec<i64>> {
    let types = text
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Muse Glimmer 1.5 text_config has no layer_types"))?;
    Ok(types
        .iter()
        .enumerate()
        .filter(|(_, kind)| kind.as_str() == Some("full_attention"))
        .map(|(idx, _)| idx as i64)
        .collect())
}

fn int_list(value: Option<&Value>) -> Option<Vec<i64>> {
    value?
        .as_array()?
        .iter()
        .map(Value::as_i64)
        .collect::<Option<Vec<_>>>()
}

/// Refuse a QAT spec this runtime does not reproduce; return the K/V group
/// size of the global layers.
fn check_qat_spec(spec: &Value, text: &Value) -> Result<i32> {
    let version = spec.get("schema_version").and_then(Value::as_str);
    if version != Some(QAT_SPEC_VERSION) {
        bail!(
            "Unsupported Muse Glimmer {QAT_SPEC_FILE} schema_version {version:?}, expected \
             {QAT_SPEC_VERSION:?}"
        );
    }
    let weights = spec.get("weights").cloned().unwrap_or(Value::Null);
    if (
        weights.get("format").and_then(Value::as_str),
        weights.get("bits").and_then(Value::as_i64),
        weights.get("group_size").and_then(Value::as_i64),
    ) != (
        Some(FRACTIONAL_Q4),
        Some(4),
        Some(i64::from(PACKED_GROUP_SIZE)),
    ) {
        bail!(
            "Muse Glimmer QAT weight quantization {weights} is not packed 4-bit fractional \
             weights in groups of {PACKED_GROUP_SIZE}"
        );
    }
    let activations = spec.get("activations").cloned().unwrap_or(Value::Null);
    if (
        activations.get("format").and_then(Value::as_str),
        activations.get("granularity").and_then(Value::as_str),
        activations.get("symmetry").and_then(Value::as_str),
    ) != (Some("int8"), Some("dynamic_per_token"), Some("symmetric"))
    {
        bail!("Unsupported Muse Glimmer QAT activation quantization: {activations}");
    }
    let kv = spec.get("kv_cache").cloned().unwrap_or(Value::Null);
    let head_dim = text.get("head_dim").and_then(Value::as_i64).unwrap_or(0);
    let group_size = kv.get("group_size").and_then(Value::as_i64).unwrap_or(0);
    if kv.get("format").and_then(Value::as_str) != Some(FRACTIONAL_Q4)
        || kv.get("bits").and_then(Value::as_i64) != Some(4)
        || group_size <= 0
        || group_size % 2 != 0
        || head_dim <= 0
        || head_dim % group_size != 0
    {
        // The K round trip gathers each group from both rotary halves, so the
        // group must be even; an odd one would panic at the first forward.
        bail!(
            "Unsupported Muse Glimmer QAT K/V quantization {kv}: group_size must be a positive \
             even divisor of head_dim {head_dim}"
        );
    }
    let global = global_layers(text)?;
    for (key, value) in [
        (
            "global_nope_layer_indices",
            spec.get("global_nope_layer_indices"),
        ),
        ("kv_cache.layer_indices", kv.get("layer_indices")),
    ] {
        if let Some(value) = value
            && int_list(Some(value)).as_ref() != Some(&global)
        {
            bail!(
                "Muse Glimmer QAT spec {key} {value} does not match the decoder's global layers \
                 {global:?}"
            );
        }
    }
    i32::try_from(group_size).map_err(|_| anyhow!("Muse Glimmer K/V group size out of range"))
}

/// Convert every packed `fractional_q4` module of a 1.5 weight map to MLX
/// affine 4-bit (`.weight` uint32, FP32 `.scales` and `.biases` in groups of
/// [`MLX_GROUP_SIZE`]); unpacked tensors (the norms) pass through.
pub(crate) fn convert_fractional_q4_weights(mut weights: WeightMap) -> Result<WeightMap> {
    let prefixes: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(PACKED_SUFFIX).map(str::to_string))
        .collect();
    if prefixes.is_empty() {
        bail!(
            "Muse Glimmer 1.5 config declares fractional_q4, but the checkpoint holds no \
             {PACKED_SUFFIX} tensors"
        );
    }
    for prefix in prefixes {
        let packed = weights
            .remove(&format!("{prefix}{PACKED_SUFFIX}"))
            .ok_or_else(|| anyhow!("missing {prefix}{PACKED_SUFFIX}"))?;
        let scale = weights
            .remove(&format!("{prefix}{SCALE_SUFFIX}"))
            .ok_or_else(|| anyhow!("Muse Glimmer packed module {prefix} has no {SCALE_SUFFIX}"))?;
        let offset = weights
            .remove(&format!("{prefix}{OFFSET_SUFFIX}"))
            .ok_or_else(|| anyhow!("Muse Glimmer packed module {prefix} has no {OFFSET_SUFFIX}"))?;
        let (weight, scales, biases) = convert_module(&prefix, &packed, &scale, &offset)?;
        for (suffix, array) in [
            (".weight", weight),
            (".scales", scales),
            (".biases", biases),
        ] {
            let key = format!("{prefix}{suffix}");
            if weights.contains_key(&key) {
                bail!("Muse Glimmer packed module {prefix} also ships {key}");
            }
            weights.insert(key, array);
        }
    }
    if let Some(stray) = weights
        .keys()
        .find(|key| key.ends_with(SCALE_SUFFIX) || key.ends_with(OFFSET_SUFFIX))
    {
        bail!("Muse Glimmer quantization tensor {stray} has no matching {PACKED_SUFFIX}");
    }
    Ok(weights)
}

type Converted = (
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
    mlxcel_core::UniquePtr<mlxcel_core::MlxArray>,
);

fn convert_module(
    prefix: &str,
    packed: &mlxcel_core::MlxArray,
    scale: &mlxcel_core::MlxArray,
    offset: &mlxcel_core::MlxArray,
) -> Result<Converted> {
    let packed_shape = mlxcel_core::array_shape(packed);
    let scale_shape = mlxcel_core::array_shape(scale);
    if mlxcel_core::array_dtype(packed) != UINT8
        || mlxcel_core::array_dtype(scale) != FLOAT16
        || mlxcel_core::array_dtype(offset) != FLOAT16
    {
        bail!(
            "Muse Glimmer packed module {prefix} must hold uint8 codes with float16 scale and \
             offset"
        );
    }
    let [rows, half_k] = packed_shape[..] else {
        bail!("Muse Glimmer packed module {prefix} codes must be 2-D, got {packed_shape:?}");
    };
    let k = i64::from(half_k) * 2;
    let groups = k / i64::from(PACKED_GROUP_SIZE);
    if rows <= 0
        || k <= 0
        || k % i64::from(PACKED_GROUP_SIZE) != 0
        || scale_shape != [rows, groups as i32]
        || mlxcel_core::array_shape(offset) != scale_shape
    {
        bail!(
            "Muse Glimmer packed module {prefix}: codes {packed_shape:?} need scale and offset \
             of shape [{rows}, {groups}], got {scale_shape:?} and {:?}",
            mlxcel_core::array_shape(offset)
        );
    }
    let repeat = PACKED_GROUP_SIZE / MLX_GROUP_SIZE;
    let packed = mlxcel_core::contiguous(packed, false);
    let weight = mlxcel_core::view(&packed, UINT32);
    let scale32 = mlxcel_core::astype(scale, FLOAT32);
    let bias32 = mlxcel_core::multiply(&mlxcel_core::astype(offset, FLOAT32), &scale32);
    let scales = mlxcel_core::repeat(&scale32, repeat, -1);
    let biases = mlxcel_core::repeat(&bias32, repeat, -1);
    // Materialize now so the FP16 sources are released module by module
    // rather than all at the first forward.
    for array in [&weight, &scales, &biases] {
        mlxcel_core::eval(array);
    }
    if mlxcel_core::array_shape(&weight) != [rows, half_k / 4] {
        bail!("Muse Glimmer packed module {prefix}: codes {packed_shape:?} do not view as uint32");
    }
    Ok((weight, scales, biases))
}

#[cfg(test)]
#[path = "muse_glimmer_fractional_q4_tests.rs"]
mod tests;
