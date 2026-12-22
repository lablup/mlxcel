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

//! Vendor block FP8 on the Qwen4-Exp / Qwen4-MoE path (issue #3768).
//!
//! `Qwen/Qwen4-35B-A3B-FP8` stores two kinds of E4M3 tensors:
//!
//! * every routed expert projection, one `[out, in]` tensor per expert with a
//!   `.weight_scale_inv` of one F32 multiplier per 128x128 block. These go
//!   through the shared vendor route
//!   ([`crate::models::fp8_block::requantize_block_fp8_pair`]) one projection
//!   at a time, and the stacked `switch_mlp` plane is realized before the next
//!   projection starts, so the per-expert planes and the stacked plane are
//!   never both resident for a whole layer;
//! * the PLE n-gram table, 128 row shards with no block sidecar and one
//!   per-tensor `ngram_embedding.weight_scale` for the whole table.
//!
//! The n-gram table is requantized to `mxfp8` from its *unscaled* E4M3 values
//! and the per-tensor scale is applied to the looked-up rows instead
//! ([`ROW_SCALE_SUFFIX`], read by the PLE table). An E4M3 value divided by the
//! power-of-two group scale mxfp8 picks is again an E4M3 value, so this keeps
//! the vendor's rounding; folding the non-power-of-two scale in first would
//! round every element a second time. The scale is consumed here, so
//! [`super::layout::apply_ngram_weight_scale`] never sees it and cannot apply
//! it again.
//!
//! Everything else in the checkpoint (`modules_to_not_convert`) is bf16 with
//! no sidecar and stays dense: nothing here touches a tensor that has no E4M3
//! bytes.

use std::borrow::Cow;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, dtype};
use serde_json::Value;

use crate::models::fp8_block::{
    FP8_BLOCK_SCALE_SUFFIX, Fp8BlockQuantization, decode_fp8_bytes_to_f32, e4m3_lookup_table,
    merge_quantization_block, qwen_fp8_block_quantization, requantize_block_fp8_pair,
};
use crate::models::fp8_ct::quantize_reconstructed_fp8_to_mxfp8;
use crate::models::switch_layers::INV_GLOBAL_SCALE_LEAF;

/// Diagnostic switch that leaves the n-gram table's `weight_scale` out.
///
/// `MLXCEL_QWEN4_SKIP_NGRAM_SCALE=1` loads the table without its per-tensor
/// scale. It exists for the negative-control arm of a logit trace: a reviewer
/// can show that a load which forgets the scale is a different model without
/// rebuilding. `0` or unset applies the scale; anything else is a load error.
pub const SKIP_NGRAM_SCALE_ENV: &str = "MLXCEL_QWEN4_SKIP_NGRAM_SCALE";

/// Suffix, under an n-gram table prefix, of the per-tensor row scale the PLE
/// lookup multiplies into its rows. Written only by [`convert_ngram_tables`].
pub(crate) const ROW_SCALE_SUFFIX: &str = ".fp8_row_scale";

const NGRAM_MARKER: &str = ".ngram_embedding.";

/// The vendor block FP8 layout a `qwen4_exp`-family `config.json` declares.
///
/// `Ok(None)` for every non-FP8 checkpoint; a declaration whose block is not
/// `[128, 128]` or whose format is not E4M3 is refused by name.
pub fn detect(full_config: &Value) -> Result<Option<Fp8BlockQuantization>, String> {
    qwen_fp8_block_quantization(full_config)
}

/// `full_config` with the `mxfp8` `quantization` block merged in, for
/// resolving the text config: the requantized experts and n-gram shards load
/// at `group_size: 32, bits: 8`, and every dense module still loads dense
/// because it carries no `.scales`. An explicit `quantization` block wins.
pub fn text_config_source(
    full_config: &Value,
    detected: Option<Fp8BlockQuantization>,
) -> Result<Cow<'_, Value>, String> {
    let Some(detected) = detected else {
        return Ok(Cow::Borrowed(full_config));
    };
    let mut merged = full_config.clone();
    merge_quantization_block(&mut merged, detected.effective_config())?;
    Ok(Cow::Owned(merged))
}

/// Parse [`SKIP_NGRAM_SCALE_ENV`]: `true` skips the scale.
pub fn skip_ngram_scale_override(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{SKIP_NGRAM_SCALE_ENV}={other:?} is not recognized; use 1 to load the n-gram table \
             without its weight_scale (a diagnostic control), or 0 / unset to apply it"
        )),
    }
}

/// Say what [`SKIP_NGRAM_SCALE_ENV`] did on this load. The switch is scoped
/// to an FP8 table whose scale [`convert_ngram_tables`] consumes: the
/// ModelOpt pack's (issue #4163) or the vendor build's. A dense or affine
/// table keeps its scale, and with `ple_storage` a non-unit scale is still
/// refused by the layout pass.
pub(crate) fn warn_skipped_ngram_scale(modelopt_table: bool, vendor_table: bool) {
    if modelopt_table {
        tracing::warn!(
            "{SKIP_NGRAM_SCALE_ENV}: the ModelOpt FP8 n-gram table loads without its weight_scale"
        );
    } else if vendor_table {
        tracing::warn!(
            "{SKIP_NGRAM_SCALE_ENV}: the FP8 n-gram table loads without its weight_scale"
        );
    } else {
        tracing::warn!(
            "{SKIP_NGRAM_SCALE_ENV} has no effect: it applies only to a vendor or ModelOpt FP8 \
             n-gram table loaded from the checkpoint shards"
        );
    }
}

/// Requantize the block-FP8 experts of one projection under `prefix`
/// (`{prefix}.experts.{e}.{projection}`) to `mxfp8` pairs.
///
/// Used by: [`super::sanitize::canonicalize_expert_block`], for the target
/// and for the `qwen4_exp_mtp` drafter's head.
pub(crate) fn requantize_expert_projection(
    weights: &mut WeightMap,
    prefix: &str,
    projection: &str,
    num_experts: usize,
    block: usize,
    lut: &MlxArray,
) -> Result<(), String> {
    let mut capability_checked = false;
    for expert in 0..num_experts {
        let module = format!("{prefix}.experts.{expert}.{projection}");
        if weights.contains_key(&format!("{module}{FP8_BLOCK_SCALE_SUFFIX}")) {
            if !capability_checked {
                // The target layout is mxfp8; refuse by name on a backend that
                // cannot run it, as `requantize_block_fp8_weights` does.
                crate::models::fp8_block::require_native_mxfp8("Qwen4-Exp FP8 experts")?;
                capability_checked = true;
            }
            requantize_block_fp8_pair(weights, &module, block, lut)?;
            continue;
        }
        let weight_key = format!("{module}.weight");
        let Some(weight) = weights.get(&weight_key) else {
            // Stop at the first absent expert instead of probing the whole
            // configured count: `stack_per_expert` reports it by name.
            break;
        };
        if mlxcel_core::array_dtype(weight) == dtype::UINT8
            && !weights.contains_key(&format!("{module}.scales"))
        {
            return Err(format!(
                "Qwen4-Exp checkpoint stores {weight_key} as raw FP8 bytes but has no \
                 {module}{FP8_BLOCK_SCALE_SUFFIX} sidecar to read them by"
            ));
        }
    }
    Ok(())
}

/// Realize the stacked plane of one projection so its per-expert sources are
/// released before the next projection is reconstructed. `inv_global_scale`
/// is the per-expert tensor scale of a ModelOpt NVFP4 plane (issue #4163);
/// the vendor FP8 planes carry none.
pub(crate) fn realize_stacked(weights: &WeightMap, prefix: &str, projection: &str) {
    for suffix in ["weight", "scales", INV_GLOBAL_SCALE_LEAF] {
        if let Some(plane) = weights.get(&format!("{prefix}.switch_mlp.{projection}.{suffix}")) {
            mlxcel_core::eval(plane);
        }
    }
}

/// Read a per-tensor n-gram `weight_scale` as one finite, non-zero `f32`.
fn read_scalar_scale(key: &str, scale: &MlxArray) -> Result<f32, String> {
    let shape = mlxcel_core::array_shape(scale);
    if !shape.iter().all(|&dim| dim == 1) {
        return Err(format!(
            "Qwen4-Exp {key} must be a scalar, got shape {shape:?}"
        ));
    }
    let scale = mlxcel_core::reshape(&mlxcel_core::astype(scale, dtype::FLOAT32), &[]);
    mlxcel_core::eval(&scale);
    let value = mlxcel_core::item_f32(&scale);
    if !value.is_finite() || value == 0.0 {
        return Err(format!(
            "Qwen4-Exp {key} = {value} is not a usable n-gram table scale; it must be finite and \
             non-zero"
        ));
    }
    Ok(value)
}

/// Whether `key` is a table tensor under an n-gram embedding that still holds
/// raw bytes: a `uint8` `.weight` with no `.scales` beside it.
fn is_raw_ngram_part(weights: &WeightMap, key: &str, value: &MlxArray) -> bool {
    key.contains(NGRAM_MARKER)
        && key.ends_with(".weight")
        && mlxcel_core::array_dtype(value) == dtype::UINT8
        && !weights.contains_key(&format!("{}.scales", &key[..key.len() - ".weight".len()]))
}

/// Requantize every E4M3 n-gram table part to `mxfp8` and replace the table's
/// `weight_scale` with a [`ROW_SCALE_SUFFIX`] the lookup applies.
///
/// Each part is decoded, quantized and realized before the next one starts,
/// so the 20.5B-parameter table stays near one byte per parameter during the
/// load. `apply_scale == false` is the [`SKIP_NGRAM_SCALE_ENV`] control: the
/// scale is still validated and consumed, but no row scale is written.
///
/// A raw part whose table has no `weight_scale` is refused: E4M3 bytes read
/// with an implicit 1.0 scale are a different table.
pub(crate) fn convert_ngram_tables(
    weights: &mut WeightMap,
    apply_scale: bool,
) -> Result<(), String> {
    let mut parts: Vec<String> = weights
        .iter()
        .filter(|(key, value)| is_raw_ngram_part(weights, key, value))
        .map(|(key, _)| key.clone())
        .collect();
    if parts.is_empty() {
        return Ok(());
    }
    parts.sort();
    crate::models::fp8_block::require_native_mxfp8("Qwen4-Exp FP8 n-gram table")?;
    let lut = e4m3_lookup_table();

    let mut tables: Vec<String> = parts
        .iter()
        .filter_map(|key| {
            key.find(NGRAM_MARKER)
                .map(|at| key[..at + NGRAM_MARKER.len() - 1].to_string())
        })
        .collect();
    tables.sort();
    tables.dedup();
    for table in &tables {
        let scale_key = format!("{table}.weight_scale");
        let scale = weights.remove(&scale_key).ok_or_else(|| {
            format!(
                "Qwen4-Exp n-gram table {table} stores FP8 (uint8) rows but no {scale_key}; the \
                 rows cannot be read without their per-tensor scale"
            )
        })?;
        let value = read_scalar_scale(&scale_key, &scale)?;
        tracing::info!(table = %table, weight_scale = value, apply_scale, "Qwen4-Exp FP8 n-gram table scale");
        if apply_scale && value != 1.0 {
            weights.insert(
                format!("{table}{ROW_SCALE_SUFFIX}"),
                mlxcel_core::from_slice_f32(&[value], &[1]),
            );
        }
    }

    let started = std::time::Instant::now();
    for key in &parts {
        let raw = weights
            .remove(key)
            .ok_or_else(|| format!("Internal error: n-gram part {key} disappeared"))?;
        let (decoded, _, _) = decode_fp8_bytes_to_f32(key, &raw, &lut)?;
        drop(raw);
        let (packed, scales) = quantize_reconstructed_fp8_to_mxfp8(key, &decoded)?;
        let module = &key[..key.len() - ".weight".len()];
        weights.insert(key.clone(), packed);
        weights.insert(format!("{module}.scales"), scales);
    }
    tracing::info!(
        parts = parts.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "Qwen4-Exp FP8 n-gram table requantized to mxfp8"
    );
    Ok(())
}

/// The per-tensor row scale [`convert_ngram_tables`] left for `table`, if any.
///
/// The sanitizer refuses checkpoint tensors under [`ROW_SCALE_SUFFIX`], so the
/// value here is the one the FP8 pass wrote; it is still validated as a
/// finite, non-zero scalar so a bad entry is a load error, not an MLX abort.
///
/// Used by: the PLE n-gram table (`ShardedEmbedding`) constructors.
pub(crate) fn ngram_row_scale(weights: &WeightMap, table: &str) -> Result<Option<f32>, String> {
    let key = format!("{table}{ROW_SCALE_SUFFIX}");
    match weights.get(&key) {
        None => Ok(None),
        Some(scale) => read_scalar_scale(&key, scale).map(Some),
    }
}

/// Refuse any tensor that still holds raw FP8 after sanitize: a leftover
/// `.weight_scale_inv` (a sidecar nothing consumed), or a `uint8` `.weight`
/// with no `.scales` (E4M3 bytes with no scale at all). Either would otherwise
/// load as a dense table of byte values.
pub(crate) fn reject_raw_fp8(weights: &WeightMap, what: &str) -> Result<(), String> {
    let mut sidecars: Vec<&String> = weights
        .keys()
        .filter(|key| key.ends_with(FP8_BLOCK_SCALE_SUFFIX))
        .collect();
    sidecars.sort();
    if let Some(key) = sidecars.first() {
        return Err(format!(
            "{what} still holds the FP8 block-scale sidecar {key} after the FP8 pass: no \
             supported route consumes it"
        ));
    }
    let mut raw: Vec<&String> = weights
        .iter()
        .filter(|(key, value)| {
            key.ends_with(".weight")
                && mlxcel_core::array_dtype(value) == dtype::UINT8
                && !weights.contains_key(&format!("{}.scales", &key[..key.len() - ".weight".len()]))
        })
        .map(|(key, _)| key)
        .collect();
    raw.sort();
    if let Some(key) = raw.first() {
        return Err(format!(
            "{what} tensor {key} holds raw 8-bit (FP8) bytes with no scale to read them by; the \
             checkpoint is missing its weight_scale_inv sidecar or its quantization_config"
        ));
    }
    Ok(())
}

/// Whether a `config.json` declares FP8 weights of any layout (`quant_method:
/// "fp8"`, top level or in `text_config`), whether or not this loader accepts
/// the geometry. Used to keep paths that read checkpoint bytes directly
/// (expert streaming, `prepare-ple`) away from FP8 bytes.
///
/// Used by: expert streaming (`stream::ExpertStream::resolve`,
/// `stream::preflight_resident_bytes`) and `ple_prepare`.
pub fn declares_fp8(full_config: &Value) -> bool {
    full_config
        .get("quantization_config")
        .or_else(|| {
            full_config
                .get("text_config")
                .and_then(|text| text.get("quantization_config"))
        })
        .and_then(|quant| quant.get("quant_method"))
        .and_then(Value::as_str)
        .is_some_and(|method| method.eq_ignore_ascii_case("fp8"))
}

#[cfg(test)]
#[path = "qwen4_exp_fp8_tests.rs"]
mod tests;
