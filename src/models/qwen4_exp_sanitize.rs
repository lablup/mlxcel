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

//! Qwen4-Exp checkpoint key canonicalization, mirroring upstream
//! `Model.sanitize` (`mlx_vlm/models/qwen4_exp/qwen4_exp.py`).
//!
//! Canonical text keys are `model.*` and `lm_head.*`, vision keys are
//! `vision_tower.*`. Hugging Face (`model.language_model.*`, `model.visual.*`),
//! mlx-vlm (`language_model.model.*`) and mlx-lm/OptiQ (`model.*`,
//! `model.vision_tower.*`) layouts all map onto them. What the layouts
//! disagree on beyond key names (norm storage, the merged block inject, the
//! n-gram `weight_scale`) is resolved in [`super::layout`].

use std::collections::BTreeSet;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::ResolvedQwen4ExpConfig;
use super::fp8;
use super::layout::{self, NormStorage};
use super::modelopt::{self, ModelOptPlan};

pub struct SanitizedWeights {
    pub text: WeightMap,
    pub vision: WeightMap,
    /// How the checkpoint stored its zero-centered norms, as decided from the
    /// key layout. `text` always holds `w`; this records what was undone.
    /// `None` when the checkpoint has no such norm.
    pub norm_storage: Option<NormStorage>,
    /// `(block_inject_weight module, input_mix_weight_down module)` for every
    /// hyper-connection whose inject was split out of a merged mix-down. The
    /// inject has no `quantization` entry of its own, so the loader hands
    /// these to [`super::config::QuantizationTable::inherit`].
    pub split_injects: Vec<(String, String)>,
    /// The vision tower came in mlx-lm's layout (`model.vision_tower.*`),
    /// whose patch embedding is a 2-D `Linear` in `[C, T, H, W]` order.
    pub mlx_lm_vision: bool,
}

/// What the caller knows about the checkpoint beyond its tensors.
#[derive(Debug, Clone, Copy, Default)]
pub struct SanitizeOptions {
    /// `config.json` carries an `optiq_vision` block: OptiQ's converter
    /// folded `1 + w` into the stored norms.
    pub optiq_marker: bool,
    /// Skip the layout detection and treat the norms as stored this way.
    /// Production loads leave it `None`; the layout-parity negative control
    /// sets it to show that a skipped detection is a wrong model.
    pub norm_storage_override: Option<NormStorage>,
    /// `config.json` declares vendor block FP8 with this block extent
    /// (issue #3768): the `.weight_scale_inv` experts and the E4M3 n-gram
    /// table are requantized to `mxfp8`. `None` refuses any FP8 tensor.
    pub fp8_block: Option<usize>,
    /// Load the n-gram table without its `weight_scale`
    /// ([`super::fp8::SKIP_NGRAM_SCALE_ENV`]). A diagnostic control only.
    pub skip_ngram_weight_scale: bool,
    /// `config.json` declares a ModelOpt pack (issue #4163): the routed
    /// experts' NVFP4 triplets are repacked and stacked with their tensor
    /// scales, and a per-tensor FP8 n-gram table is requantized to `mxfp8`.
    /// `None` leaves every other checkpoint's load exactly as it was.
    pub modelopt: Option<ModelOptPlan>,
}

pub(crate) fn canonical_key(key: &str) -> String {
    let key = if let Some(rest) = key.strip_prefix("model.language_model.visual.") {
        format!("vision_tower.{rest}")
    } else if let Some(rest) = key.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = key.strip_prefix("language_model.model.") {
        format!("model.{rest}")
    } else if let Some(rest) = key.strip_prefix("language_model.lm_head") {
        format!("lm_head{rest}")
    } else if let Some(rest) = key.strip_prefix("model.visual.") {
        format!("vision_tower.{rest}")
    } else if let Some(rest) = key.strip_prefix("model.vision_tower.") {
        // mlx-lm keeps the tower inside the text model (ml-explore/mlx-lm#2141).
        format!("vision_tower.{rest}")
    } else {
        key.to_string()
    };
    rename_ngram_shard(&key)
}

/// `.ngram_embedding.shard_N` -> `.ngram_embedding.shards.N`, as a tensor
/// key (`...shard_N.weight`) or a quantization module path (`...shard_N`).
fn rename_ngram_shard(key: &str) -> String {
    const MARKER: &str = ".ngram_embedding.shard_";
    let Some(start) = key.find(MARKER) else {
        return key.to_string();
    };
    let digits_start = start + MARKER.len();
    let digits_len = key[digits_start..]
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    let rest = &key[digits_start + digits_len..];
    if digits_len == 0 || !(rest.is_empty() || rest.starts_with('.')) {
        return key.to_string();
    }
    format!(
        "{}.ngram_embedding.shards.{}{}",
        &key[..start],
        &key[digits_start..digits_start + digits_len],
        &key[digits_start + digits_len..]
    )
}

/// Canonicalize keys, drop what the base model does not use, and bring the
/// expert and convolution tensors into the layout the loader reads.
pub fn sanitize_weights(
    weights: WeightMap,
    config: &ResolvedQwen4ExpConfig,
) -> Result<SanitizedWeights, String> {
    sanitize_weights_with(weights, config, SanitizeOptions::default())
}

/// [`sanitize_weights`] with the loader's knowledge of `config.json`.
pub fn sanitize_weights_with(
    weights: WeightMap,
    config: &ResolvedQwen4ExpConfig,
    options: SanitizeOptions,
) -> Result<SanitizedWeights, String> {
    // Decided on the original keys: canonicalization erases the prefix that
    // tells a `w` checkpoint from a `1 + w` one.
    let norm_storage = match options.norm_storage_override {
        Some(storage) => Some(storage),
        None => {
            layout::detect_norm_storage(weights.keys().map(String::as_str), options.optiq_marker)
                .map_err(|error| error.to_string())?
        }
    };
    let mlx_lm_vision = weights
        .keys()
        .any(|key| key.starts_with("model.vision_tower."));

    if options.fp8_block.is_none()
        && let Some(key) = weights.keys().find(|key| key.ends_with("weight_scale_inv"))
    {
        return Err(format!(
            "Qwen4-Exp checkpoint stores block-scaled FP8 tensors (`weight_scale_inv`, e.g. \
             `{key}`), but config.json declares no supported FP8 quantization_config \
             (quant_method \"fp8\", E4M3, weight_block_size [128, 128])"
        ));
    }

    // The row scale is written only by the FP8 pass; a checkpoint tensor
    // under that name would otherwise rescale the n-gram table.
    if let Some(key) = weights
        .keys()
        .find(|key| key.ends_with(fp8::ROW_SCALE_SUFFIX))
    {
        return Err(format!(
            "Qwen4-Exp checkpoint tensor `{key}` uses the reserved suffix `{}`, which only the \
             loader's FP8 n-gram pass may write",
            fp8::ROW_SCALE_SUFFIX
        ));
    }

    let mut text = WeightMap::new();
    let mut vision = WeightMap::new();
    for (key, value) in weights {
        // The MTP predictor is a separate speculative artifact: the
        // `qwen4_exp_mtp` drafter loads it from its own directory, or from
        // this same checkpoint when it keeps the head (issue #2917,
        // `Qwen4ExpMtpDraftModel::from_target_checkpoint`), so the target
        // never reads these keys.
        if is_mtp_key(&key) {
            continue;
        }
        let key = canonical_key(&key);
        if is_mtp_key(&key) {
            continue;
        }
        if key.starts_with("vision_tower.") {
            vision.insert(key, value);
            continue;
        }
        if config.raw.tie_word_embeddings && key.starts_with("lm_head.") {
            continue;
        }
        let value = if key.ends_with("conv1d.weight") && conv_needs_moveaxis(&value) {
            mlxcel_core::moveaxis(&value, 2, 1)
        } else {
            value
        };
        text.insert(key, value);
    }

    // Visit the layers whose experts the checkpoint stores rather than
    // `0..num_hidden_layers`: the config count is unbounded until the loader
    // fails on the first missing layer.
    let expert_blocks: BTreeSet<String> = text
        .keys()
        .filter_map(|key| {
            let (layer, rest) = key.strip_prefix("model.layers.")?.split_once('.')?;
            rest.starts_with("mlp.experts.")
                .then(|| format!("model.layers.{layer}.mlp"))
        })
        .collect();
    let modelopt_experts = options.modelopt.is_some_and(|plan| plan.nvfp4_experts);
    if modelopt_experts {
        modelopt::repack_expert_triplets(&mut text)?;
    }
    for prefix in &expert_blocks {
        let route = ExpertRoute {
            fp8_block: options.fp8_block,
            modelopt: modelopt_experts,
        };
        stack_expert_block(&mut text, prefix, config.raw.num_experts, route)?;
        if modelopt_experts {
            // A stacked plane cannot reuse the buffers its per-expert sources
            // freed, so the cache would grow to a second copy of the experts.
            mlxcel_core::clear_memory_cache();
        }
    }
    if options.modelopt.is_some() {
        modelopt::refuse_unstacked_expert_tensors(&text)?;
    }
    let modelopt_table =
        options.modelopt.is_some_and(|plan| plan.fp8_ngram_table) && config.ple_storage.is_none();
    if modelopt_table {
        // The table is the vendor FP8 build's: raw E4M3 row shards and one
        // per-tensor scale, applied per looked-up row.
        fp8::convert_ngram_tables(&mut text, !options.skip_ngram_weight_scale)?;
        mlxcel_core::clear_memory_cache();
    }
    if let Some(block) = options.fp8_block {
        // Block-FP8 projections outside the experts (none in the released
        // checkpoint) take the same route one tensor at a time.
        text = crate::models::fp8_block::requantize_block_fp8_weights(text, block)?;
        // An external table is read from its manifest; its shards are dropped
        // below and its scale is checked by `apply_ngram_weight_scale`.
        if config.ple_storage.is_none() {
            fp8::convert_ngram_tables(&mut text, !options.skip_ngram_weight_scale)?;
        }
    }
    // The switch is scoped to the FP8 table, whose scale `convert_ngram_tables`
    // consumes above. A dense or affine table keeps its scale, and with
    // `ple_storage` a non-unit scale is still refused below.
    if options.skip_ngram_weight_scale {
        let vendor_table = options.fp8_block.is_some() && config.ple_storage.is_none();
        fp8::warn_skipped_ngram_scale(modelopt_table, vendor_table);
    }

    layout::apply_ngram_weight_scale(&mut text, config.ple_storage.is_some())
        .map_err(|error| error.to_string())?;
    // An external table is read from its manifest, whatever the shards
    // still hold.
    if config.ple_storage.is_some() {
        text.retain(|key, _| !key.contains(".ple.ple_embedding.ngram_embedding."));
    }
    let split_injects =
        layout::split_merged_block_inject(&mut text, config).map_err(|error| error.to_string())?;
    if norm_storage == Some(NormStorage::Folded) {
        layout::unfold_zero_centered_norms(&mut text);
    }
    fp8::reject_raw_fp8(&text, "Qwen4-Exp text model")?;
    fp8::reject_raw_fp8(&vision, "Qwen4-Exp vision tower")?;
    Ok(SanitizedWeights {
        text,
        vision,
        norm_storage,
        split_injects,
        mlx_lm_vision,
    })
}

/// The MTP head's prefixes in every checkpoint layout: raw Hugging Face
/// (`mtp.`), the mlx-vlm VLM wrapper (`language_model.mtp.`) and the
/// canonical text layout (`model.mtp.`), the three upstream's drafter
/// `sanitize` strips.
///
/// Delegates to core's [`mlxcel_core::drafter::is_qwen4_exp_mtp_tensor_name`],
/// which the drafter-kind probe uses too, so what the target skips and what
/// the drafter detects and loads cannot drift apart (issue #2917).
///
/// Used by: [`sanitize_weights`], the `qwen4_exp_mtp` drafter's sanitize and
/// its embedded-head loader.
pub(crate) fn is_mtp_key(key: &str) -> bool {
    mlxcel_core::drafter::is_qwen4_exp_mtp_tensor_name(key)
}

/// Bring one MoE block's expert tensors into the stacked `switch_mlp` layout
/// the loader reads: per-expert `experts.{e}.*` tensors are stacked, and a
/// fused `experts.gate_up_proj` is split into `gate_proj` / `up_proj` with
/// `down_proj` moved alongside.
///
/// With `fp8_block` set, each projection's block-FP8 experts are first
/// requantized to `mxfp8` and the stacked plane is realized before the next
/// projection starts (issue #3768), so a layer never holds its per-expert
/// planes and its stacked planes at once.
///
/// Used by: [`sanitize_weights`], the `qwen4_exp_mtp` drafter's sanitize
/// (under its `layers.0.mlp` prefix).
pub(crate) fn canonicalize_expert_block(
    weights: &mut WeightMap,
    prefix: &str,
    num_experts: usize,
    fp8_block: Option<usize>,
) -> Result<(), String> {
    let route = ExpertRoute {
        fp8_block,
        modelopt: false,
    };
    stack_expert_block(weights, prefix, num_experts, route)
}

/// How one MoE block's per-expert tensors reach the stacked layout.
#[derive(Debug, Clone, Copy)]
struct ExpertRoute {
    /// Vendor block FP8: requantize each expert to `mxfp8` first.
    fp8_block: Option<usize>,
    /// ModelOpt NVFP4 (issue #4163): the triplet repack left a `global_scale`
    /// beside each expert plane, stacked into `inv_global_scale`.
    modelopt: bool,
}

/// [`canonicalize_expert_block`] for a given route. On either quantized
/// route the stacked plane of a projection is realized before the next
/// projection starts.
fn stack_expert_block(
    weights: &mut WeightMap,
    prefix: &str,
    num_experts: usize,
    route: ExpertRoute,
) -> Result<(), String> {
    let lut = route
        .fp8_block
        .map(|_| crate::models::fp8_block::e4m3_lookup_table());
    for projection in ["gate_proj", "up_proj", "down_proj"] {
        if let (Some(block), Some(lut)) = (route.fp8_block, &lut) {
            fp8::requantize_expert_projection(
                weights,
                prefix,
                projection,
                num_experts,
                block,
                lut,
            )?;
        }
        stack_per_expert(weights, prefix, projection, num_experts)?;
        if route.modelopt {
            modelopt::stack_expert_global_scale(weights, prefix, projection, num_experts)?;
        }
        if route.fp8_block.is_some() || route.modelopt {
            fp8::realize_stacked(weights, prefix, projection);
        }
    }
    split_fused_gate_up(weights, prefix)
}

fn conv_needs_moveaxis(value: &MlxArray) -> bool {
    let shape = mlxcel_core::array_shape(value);
    shape.len() == 3 && shape[2] != 1
}

const EXPERT_SUFFIXES: [&str; 4] = ["weight", "scales", "biases", "bias"];

/// `{prefix}.experts.{e}.{projection}.{suffix}` for every expert ->
/// `{prefix}.switch_mlp.{projection}.{suffix}` stacked on a leading expert axis.
fn stack_per_expert(
    weights: &mut WeightMap,
    prefix: &str,
    projection: &str,
    num_experts: usize,
) -> Result<(), String> {
    for suffix in EXPERT_SUFFIXES {
        if !weights.contains_key(&format!("{prefix}.experts.0.{projection}.{suffix}")) {
            continue;
        }
        let parts = take_expert_parts(weights, prefix, projection, suffix, num_experts)?;
        weights.insert(
            format!("{prefix}.switch_mlp.{projection}.{suffix}"),
            mlxcel_core::utils::stack_arrays(&parts, 0),
        );
    }
    Ok(())
}

/// Remove `{prefix}.experts.{e}.{projection}.{suffix}` for every expert:
/// each must be present and match expert 0's shape and dtype. The stack
/// would otherwise promote a mixed set silently (a `float16` block-scale
/// plane among `uint8` ones loads as wrong scales, or fails at the first
/// token inside a non-fallible FFI call).
pub(super) fn take_expert_parts(
    weights: &mut WeightMap,
    prefix: &str,
    projection: &str,
    suffix: &str,
    num_experts: usize,
) -> Result<Vec<UniquePtr<MlxArray>>, String> {
    let mut parts: Vec<UniquePtr<MlxArray>> = Vec::new();
    let mut first_shape = None;
    for expert in 0..num_experts {
        let key = format!("{prefix}.experts.{expert}.{projection}.{suffix}");
        let part = weights
            .remove(&key)
            .ok_or_else(|| format!("Qwen4-Exp checkpoint is missing {key}"))?;
        let shape = mlxcel_core::array_shape(&part);
        let part_dtype = mlxcel_core::array_dtype(&part);
        match &first_shape {
            None => first_shape = Some((shape, part_dtype)),
            Some((first, _)) if *first != shape => {
                return Err(format!(
                    "{key} has shape {shape:?}, but expert 0 has {first:?}: \
                     the experts cannot be stacked"
                ));
            }
            Some((_, first_dtype)) if *first_dtype != part_dtype => {
                return Err(format!(
                    "{key} has dtype {part_dtype}, but expert 0 has {first_dtype}: \
                     the experts cannot be stacked"
                ));
            }
            Some(_) => {}
        }
        parts.push(part);
    }
    Ok(parts)
}

/// Fused `{prefix}.experts.gate_up_proj` (`[experts, 2 * intermediate, hidden]`)
/// -> `switch_mlp.gate_proj` / `switch_mlp.up_proj`, and
/// `{prefix}.experts.down_proj` -> `switch_mlp.down_proj`.
fn split_fused_gate_up(weights: &mut WeightMap, prefix: &str) -> Result<(), String> {
    let source = format!("{prefix}.experts.gate_up_proj");
    let has_fused =
        weights.contains_key(&source) || weights.contains_key(&format!("{source}.weight"));
    if !has_fused {
        return Ok(());
    }
    for name in ["gate_up_proj", "down_proj"] {
        let key = format!("{prefix}.experts.{name}");
        if let Some(scales) = weights.remove(&format!("{key}_scales")) {
            weights.insert(format!("{key}.scales"), scales);
        }
        if let Some(bare) = weights.remove(&key) {
            weights.insert(format!("{key}.weight"), bare);
        }
    }

    let weight_key = format!("{source}.weight");
    let rank = weights
        .get(&weight_key)
        .map(|w| mlxcel_core::array_shape(w).len())
        .unwrap_or(0);
    if rank != 3 {
        return Err(format!(
            "{source} must be [num_experts, output_rows, input_columns], got rank {rank}"
        ));
    }
    for suffix in EXPERT_SUFFIXES {
        let Some(value) = weights.remove(&format!("{source}.{suffix}")) else {
            continue;
        };
        let shape = mlxcel_core::array_shape(&value);
        let rank = if suffix == "bias" { 2 } else { 3 };
        if shape.len() != rank {
            return Err(format!(
                "{source}.{suffix} must be [num_experts, output_rows{}], got shape {shape:?}",
                if rank == 3 { ", input_columns" } else { "" }
            ));
        }
        let axis = 1;
        let rows = shape[axis];
        if rows % 2 != 0 {
            return Err(format!(
                "{source}.{suffix} has an odd fused row count {rows}"
            ));
        }
        for (half, target) in ["gate_proj", "up_proj"].into_iter().enumerate() {
            let mut start = vec![0; shape.len()];
            let mut stop = shape.clone();
            start[axis] = half as i32 * (rows / 2);
            stop[axis] = (half as i32 + 1) * (rows / 2);
            let part = mlxcel_core::slice(&value, &start, &stop);
            weights.insert(
                format!("{prefix}.switch_mlp.{target}.{suffix}"),
                mlxcel_core::contiguous(&part, false),
            );
        }
    }
    for suffix in EXPERT_SUFFIXES {
        if let Some(value) = weights.remove(&format!("{prefix}.experts.down_proj.{suffix}")) {
            weights.insert(format!("{prefix}.switch_mlp.down_proj.{suffix}"), value);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "qwen4_exp_sanitize_tests.rs"]
mod tests;
