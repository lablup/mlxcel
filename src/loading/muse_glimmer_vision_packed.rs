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

//! The Muse Glimmer 1.5 INT4 release's packed vision tower (issue #4130).
//!
//! `packed_quant_config.json` (`vision_encoder`) stores the tower's attention
//! and MLP linears post-training quantized in groups of 32 along K:
//!
//! - INT4 affine (`attn.{q_proj,k_proj,proj}`, `mlp.fc1`): `weight_packed`
//!   uint8 codes, low nibble = even column, with FP16 `weight_scale` and
//!   `weight_min`, dequantized as `q * scale + min`. That is MLX's affine
//!   4-bit layout with `biases = min`: the uint8 pairs read as little-endian
//!   uint32 are MLX's packing.
//! - INT8 symmetric (`attn.v_proj`, `mlp.fc2`): `weight` int8 codes with an
//!   FP16 `weight_scale`, dequantized as `w * scale`. As MLX affine 8-bit the
//!   codes shift to `w + 128` (uint8, four per little-endian uint32) and the
//!   bias is `-128 * scale`.
//!
//! Scales and biases load in FP32, where `128 * scale` and `q * scale + bias`
//! of the FP16 inputs are exact, so every converted plane dequantizes exactly
//! to `q * scale + min` and `w * scale` in FP32, the mmproj GGUF's Q4_1 and
//! Q8_0 dequantization the reference runs (the release's own formula then
//! rounds to BF16, which this loader does not). The patch
//! kernel, position table, norms, biases and the fusion weights ship in BF16
//! and pass through unchanged.

use anyhow::{Result, anyhow, bail};
use mlxcel_core::dtype::{FLOAT16, FLOAT32, INT8, INT32, UINT8, UINT32};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::vision::encoders::muse_glimmer::MUSE_GLIMMER_VISION_TOWER_ROOT;
use crate::vision::encoders::muse_glimmer_layers::PACKED_VISION_GROUP_SIZE;

const PACKED_SUFFIX: &str = ".weight_packed";
const WEIGHT_SUFFIX: &str = ".weight";
const SCALE_SUFFIX: &str = ".weight_scale";
const MIN_SUFFIX: &str = ".weight_min";

/// The tower linears the release packs, by storage scheme.
pub(crate) const INT4_LINEARS: &[&str] = &["attn.q_proj", "attn.k_proj", "attn.proj", "mlp.fc1"];
pub(crate) const INT8_LINEARS: &[&str] = &["attn.v_proj", "mlp.fc2"];

type Plane = (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
);

/// Convert every packed linear of the 1.5 vision tower (`num_layers` blocks)
/// to an MLX affine plane (`.weight` uint32, FP32 `.scales` and `.biases`).
/// Every block must carry all six packed linears, and no packed tensor may
/// remain under the tower root afterwards.
pub(crate) fn convert_glimmer_15_vision_weights(
    mut weights: WeightMap,
    num_layers: usize,
) -> Result<WeightMap> {
    let root = MUSE_GLIMMER_VISION_TOWER_ROOT;
    for layer in 0..num_layers {
        for (names, int4) in [(INT4_LINEARS, true), (INT8_LINEARS, false)] {
            for name in names {
                let prefix = format!("{root}.layers.{layer}.{name}");
                let (weight, scales, biases) = if int4 {
                    let packed = take(&mut weights, &prefix, PACKED_SUFFIX)?;
                    let scale = take(&mut weights, &prefix, SCALE_SUFFIX)?;
                    let min = take(&mut weights, &prefix, MIN_SUFFIX)?;
                    convert_int4_affine(&prefix, &packed, &scale, &min)?
                } else {
                    let codes = take(&mut weights, &prefix, WEIGHT_SUFFIX)?;
                    let scale = take(&mut weights, &prefix, SCALE_SUFFIX)?;
                    convert_int8_symmetric(&prefix, &codes, &scale)?
                };
                for (suffix, array) in [
                    (".weight", weight),
                    (".scales", scales),
                    (".biases", biases),
                ] {
                    let key = format!("{prefix}{suffix}");
                    if weights.insert(key.clone(), array).is_some() {
                        bail!("Muse Glimmer packed vision linear {prefix} also ships {key}");
                    }
                }
            }
        }
    }
    let tower = format!("{root}.");
    if let Some(stray) = weights.keys().find(|key| {
        key.starts_with(&tower)
            && [PACKED_SUFFIX, SCALE_SUFFIX, MIN_SUFFIX]
                .iter()
                .any(|suffix| key.ends_with(suffix))
    }) {
        bail!(
            "Muse Glimmer 1.5 vision tensor {stray} is not one of the packed linears of \
             packed_quant_config.json"
        );
    }
    Ok(weights)
}

fn take(weights: &mut WeightMap, prefix: &str, suffix: &str) -> Result<UniquePtr<MlxArray>> {
    weights.remove(&format!("{prefix}{suffix}")).ok_or_else(|| {
        anyhow!(
            "Muse Glimmer 1.5 vision linear {prefix} has no {suffix}; the release packs it per \
             packed_quant_config.json"
        )
    })
}

/// Check a `[rows, groups]` FP16 scale-like tensor against `in_features`.
fn check_group_tensor(
    prefix: &str,
    label: &str,
    tensor: &MlxArray,
    rows: i32,
    k: i64,
) -> Result<()> {
    let shape = mlxcel_core::array_shape(tensor);
    let groups = k / i64::from(PACKED_VISION_GROUP_SIZE);
    if mlxcel_core::array_dtype(tensor) != FLOAT16 || shape != [rows, groups as i32] {
        bail!(
            "Muse Glimmer packed vision linear {prefix}: {label} must be float16 [{rows}, \
             {groups}], got {shape:?}"
        );
    }
    Ok(())
}

fn convert_int4_affine(
    prefix: &str,
    packed: &MlxArray,
    scale: &MlxArray,
    min: &MlxArray,
) -> Result<Plane> {
    let shape = mlxcel_core::array_shape(packed);
    let [rows, half_k] = shape[..] else {
        bail!("Muse Glimmer packed vision linear {prefix}: codes must be 2-D, got {shape:?}");
    };
    let k = i64::from(half_k) * 2;
    if mlxcel_core::array_dtype(packed) != UINT8
        || rows <= 0
        || k <= 0
        || k % i64::from(PACKED_VISION_GROUP_SIZE) != 0
    {
        bail!(
            "Muse Glimmer packed vision linear {prefix}: INT4 codes must be uint8 [rows, K/2] \
             with K a multiple of {PACKED_VISION_GROUP_SIZE}, got {shape:?}"
        );
    }
    check_group_tensor(prefix, "weight_scale", scale, rows, k)?;
    check_group_tensor(prefix, "weight_min", min, rows, k)?;
    let packed = mlxcel_core::contiguous(packed, false);
    let weight = mlxcel_core::view(&packed, UINT32);
    let scales = mlxcel_core::astype(scale, FLOAT32);
    let biases = mlxcel_core::astype(min, FLOAT32);
    finish(prefix, weight, scales, biases, [rows, half_k / 4])
}

fn convert_int8_symmetric(prefix: &str, codes: &MlxArray, scale: &MlxArray) -> Result<Plane> {
    let shape = mlxcel_core::array_shape(codes);
    let [rows, k] = shape[..] else {
        bail!("Muse Glimmer packed vision linear {prefix}: codes must be 2-D, got {shape:?}");
    };
    if mlxcel_core::array_dtype(codes) != INT8
        || rows <= 0
        || k <= 0
        || k % PACKED_VISION_GROUP_SIZE != 0
    {
        bail!(
            "Muse Glimmer packed vision linear {prefix}: INT8 codes must be int8 [rows, K] with \
             K a multiple of {PACKED_VISION_GROUP_SIZE}, got {shape:?}"
        );
    }
    check_group_tensor(prefix, "weight_scale", scale, rows, i64::from(k))?;
    // `w * scale` as MLX affine 8-bit: `q = w + 128` in [0, 255] and
    // `bias = -128 * scale`, so `q * scale + bias = w * scale` exactly.
    let offset = mlxcel_core::from_slice_i32(&[128], &[1]);
    let shifted = mlxcel_core::add(&mlxcel_core::astype(codes, INT32), &offset);
    let unsigned = mlxcel_core::contiguous(&mlxcel_core::astype(&shifted, UINT8), false);
    let weight = mlxcel_core::view(&unsigned, UINT32);
    let scales = mlxcel_core::astype(scale, FLOAT32);
    let minus_128 = mlxcel_core::from_slice_f32(&[-128.0], &[1]);
    let biases = mlxcel_core::multiply(&scales, &minus_128);
    finish(prefix, weight, scales, biases, [rows, k / 4])
}

fn finish(
    prefix: &str,
    weight: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    expected_weight: [i32; 2],
) -> Result<Plane> {
    // Materialize now so the source codes are released linear by linear.
    for array in [&weight, &scales, &biases] {
        mlxcel_core::eval(array);
    }
    let shape = mlxcel_core::array_shape(&weight);
    if shape != expected_weight {
        bail!(
            "Muse Glimmer packed vision linear {prefix}: codes view as {shape:?}, not {expected_weight:?}"
        );
    }
    Ok((weight, scales, biases))
}

/// Whether `key` names a sidecar (`.scales` / `.biases`) of one of the six
/// packed tower linears this conversion produces, at any layer index.
pub(crate) fn is_packed_tower_sidecar(key: &str) -> bool {
    let Some(rest) = key.strip_prefix(&format!("{MUSE_GLIMMER_VISION_TOWER_ROOT}.layers.")) else {
        return false;
    };
    let Some((layer, linear)) = rest.split_once('.') else {
        return false;
    };
    let Some(linear) = linear
        .strip_suffix(".scales")
        .or_else(|| linear.strip_suffix(".biases"))
    else {
        return false;
    };
    !layer.is_empty()
        && layer.bytes().all(|b| b.is_ascii_digit())
        && INT4_LINEARS
            .iter()
            .chain(INT8_LINEARS)
            .any(|name| *name == linear)
}

#[cfg(test)]
#[path = "muse_glimmer_vision_packed_tests.rs"]
mod tests;
