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

//! NVIDIA ModelOpt packs on the Qwen4-Exp / Qwen4-MoE path (issue #4163).
//!
//! `nvidia/Qwen4-35B-A3B-NVFP4` declares `quant_method: "modelopt"`,
//! `quant_algo: "MIXED_PRECISION"` and stores two kinds of quantized tensors:
//!
//! * every routed expert projection as a ModelOpt NVFP4 triplet, one per
//!   expert: packed E2M1 codes (`weight`, `uint8`), one E4M3 scale per 16
//!   inputs (`weight_scale`) and a per-tensor `weight_scale_2`. The shared
//!   triplet repack (`sanitize::repack_nvfp4_weights_to_quantized`) turns each
//!   into an MLX `nvfp4` plane plus a `global_scale`, and the expert stacking
//!   in [`super::sanitize`] carries that scale into the stacked plane's
//!   `inv_global_scale`;
//! * the PLE n-gram table as raw E4M3 row shards with one per-tensor
//!   `weight_scale`, the layout the vendor FP8 build uses, converted by the
//!   same pass ([`super::fp8::convert_ngram_tables`]).
//!
//! Everything else (attention, the router, the shared expert, the vision
//! tower, the MTP head) is bf16 and loads dense. This module decides whether a
//! `config.json` is such a pack, refuses the declarations and tensor layouts
//! the Qwen4 loader cannot run, and holds the checks around the shared repack;
//! it decodes nothing itself.

use std::borrow::Cow;

use mlxcel_core::dtype;
use mlxcel_core::weights::WeightMap;
use serde_json::{Value, json};

use super::config::QuantizationTable;
use crate::models::fp8_block::merge_quantization_block;
use crate::models::modelopt_mixed_precision::mixed_precision_layers;

/// ModelOpt NVFP4 block size, and the only pair the stacked experts run at.
const NVFP4_PAIR: (i32, i32) = (16, 4);
/// The pair the converted n-gram shards load at (`mxfp8`).
const MXFP8_PAIR: (i32, i32) = (32, 8);

const EXPERT_PROJECTIONS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// What a ModelOpt `quantization_config` asks the Qwen4 loader to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelOptPlan {
    /// The routed experts are ModelOpt NVFP4 triplets.
    pub nvfp4_experts: bool,
    /// The PLE n-gram table is per-tensor FP8 (raw E4M3 rows, one scale).
    pub fp8_ngram_table: bool,
}

/// The ModelOpt `quantization_config` of `full_config`, when it declares one.
///
/// The block is looked up the way the vendor FP8 route looks it up (the top
/// level, else `text_config`), so one `config.json` names one declaration
/// and the two routes cannot both match it.
fn declaration(full_config: &Value) -> Option<&Value> {
    full_config
        .get("quantization_config")
        .or_else(|| {
            full_config
                .get("text_config")
                .and_then(|text| text.get("quantization_config"))
        })
        .filter(|qc| {
            qc.get("quant_method")
                .and_then(Value::as_str)
                .map(|method| method.trim().to_ascii_lowercase())
                .is_some_and(|method| matches!(method.as_str(), "modelopt" | "modelopt_fp4"))
        })
}

/// Whether a `config.json` declares ModelOpt quantization (`quant_method`
/// `modelopt` / `modelopt_fp4`, top level or in `text_config`), whether or
/// not this loader accepts its layers. Used to keep paths that read
/// checkpoint bytes directly away from E2M1 codes and E4M3 rows that only
/// mean something after the load-time repack.
///
/// Used by: expert streaming (`stream::ExpertStream::resolve`,
/// `stream::stream_geometry`), `mlxcel prepare-expert-stream` and
/// `ple_prepare`.
pub fn declares_modelopt(full_config: &Value) -> bool {
    declaration(full_config).is_some()
}

/// The layer number of a canonical `model.layers.{n}.{rest}` path and `rest`.
fn split_layer(canonical: &str) -> Option<(&str, &str)> {
    let (layer, rest) = canonical.strip_prefix("model.layers.")?.split_once('.')?;
    (!layer.is_empty() && layer.bytes().all(|b| b.is_ascii_digit())).then_some((layer, rest))
}

/// Whether `path` (any checkpoint layout) names a text layer's routed expert
/// group, `model.layers.{n}.mlp.experts`.
fn is_routed_experts_path(path: &str) -> bool {
    split_layer(&super::sanitize::canonical_key(path))
        .is_some_and(|(_, rest)| rest == "mlp.experts")
}

/// Whether `path` names a text layer's PLE n-gram table.
fn is_ngram_table_path(path: &str) -> bool {
    split_layer(&super::sanitize::canonical_key(path))
        .is_some_and(|(_, rest)| rest == "ple.ple_embedding.ngram_embedding")
}

/// `{module}` and `{leaf}` of a canonical routed-expert tensor key
/// `model.layers.{n}.mlp.experts.{e}.{projection}.{leaf}`.
fn routed_expert_tensor(key: &str) -> Option<(&str, &str)> {
    let (_, rest) = split_layer(key)?;
    let mut parts = rest.strip_prefix("mlp.experts.")?.splitn(3, '.');
    let (expert, projection, leaf) = (parts.next()?, parts.next()?, parts.next()?);
    let numbered = !expert.is_empty() && expert.bytes().all(|b| b.is_ascii_digit());
    (numbered && EXPERT_PROJECTIONS.contains(&projection) && !leaf.contains('.'))
        .then(|| (&key[..key.len() - leaf.len() - 1], leaf))
}

/// Whether a canonical key sits under some text layer's numbered experts,
/// whatever follows.
fn is_numbered_expert_key(key: &str) -> bool {
    split_layer(key)
        .and_then(|(_, rest)| rest.strip_prefix("mlp.experts."))
        .and_then(|rest| rest.split('.').next())
        .is_some_and(|expert| !expert.is_empty() && expert.bytes().all(|b| b.is_ascii_digit()))
}

/// The module kinds a plain `quant_algo: "NVFP4"` declaration must keep dense
/// through `ignore` / `exclude_modules`: everything in the text stack but the
/// routed experts.
const DENSE_MODULE_KINDS: [&str; 8] = [
    "lm_head",
    "embed_tokens",
    "hyper_connection",
    "linear_attn",
    "self_attn",
    "mlp.gate",
    "mlp.shared_expert",
    "ple",
];

/// A whole-model NVFP4 declaration loads only when its exclusion list names
/// every non-expert module kind. This is an early, coarse check on the
/// declaration: a pattern that names a kind counts for the whole kind, so an
/// exclusion list that keeps only some attention layers dense passes it. The
/// authoritative check is on the tensors at load
/// ([`repack_expert_triplets`] refuses any NVFP4 triplet outside the routed
/// experts by name), so such a pack is still refused, after its shards are
/// read rather than before.
fn check_plain_nvfp4(qc: &Value, full_config: &Value) -> Result<(), String> {
    if let Some(group) = qc.get("group_size").and_then(Value::as_i64)
        && group != i64::from(NVFP4_PAIR.0)
    {
        return Err(format!(
            "Qwen4-Exp ModelOpt quantization_config has group_size {group}; NVFP4 needs {}",
            NVFP4_PAIR.0
        ));
    }
    let patterns: Vec<&str> = ["ignore", "exclude_modules"]
        .iter()
        .filter_map(|key| qc.get(*key).and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let has_vision = full_config
        .get("vision_config")
        .is_some_and(Value::is_object)
        && full_config
            .get("language_model_only")
            .and_then(Value::as_bool)
            != Some(true);
    let kinds = DENSE_MODULE_KINDS
        .iter()
        .copied()
        .chain(has_vision.then_some("visual"));
    for kind in kinds {
        if !patterns.iter().any(|pattern| pattern.contains(kind)) {
            return Err(format!(
                "Qwen4-Exp ModelOpt quantization_config declares quant_algo \"NVFP4\" for the \
                 whole model and its ignore / exclude_modules list does not keep `{kind}` dense; \
                 only the routed experts (`mlp.experts`) load as NVFP4"
            ));
        }
    }
    Ok(())
}

/// The ModelOpt layout a `qwen4_exp`-family `config.json` declares.
///
/// `Ok(None)` unless `quant_method` is `modelopt` / `modelopt_fp4` (vendor
/// FP8 is `quant_method: "fp8"`, so the two routes cannot both match). A
/// declaration is accepted when its NVFP4 layers are routed expert groups
/// and its FP8 layer is the n-gram table; any other layer is refused by path.
pub fn detect(full_config: &Value) -> Result<Option<ModelOptPlan>, String> {
    let Some(qc) = declaration(full_config) else {
        return Ok(None);
    };
    let algo = qc
        .get("quant_algo")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let layers = qc.get("quantized_layers").and_then(Value::as_object);
    match (algo.as_str(), layers) {
        ("MIXED_PRECISION", _) | ("NVFP4" | "W4A16_NVFP4", Some(_)) => {}
        ("NVFP4" | "W4A16_NVFP4", None) => {
            check_plain_nvfp4(qc, full_config)?;
            return Ok(Some(ModelOptPlan {
                nvfp4_experts: true,
                fp8_ngram_table: false,
            }));
        }
        (other, _) => {
            return Err(format!(
                "Qwen4-Exp ModelOpt quantization_config has quant_algo {other:?}; only \
                 MIXED_PRECISION and NVFP4 packs load"
            ));
        }
    }
    // Algorithms and group sizes, and the "no quantized_layers" refusal.
    mixed_precision_layers(qc)?;
    let mut plan = ModelOptPlan {
        nvfp4_experts: false,
        fp8_ngram_table: false,
    };
    let mut paths: Vec<(&String, &Value)> = layers.into_iter().flatten().collect();
    // Deterministic order so a refusal names the same layer on every run.
    paths.sort_by(|a, b| a.0.cmp(b.0));
    for (path, entry) in paths {
        let layer_algo = entry
            .get("quant_algo")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        match layer_algo.as_str() {
            "NVFP4" | "W4A16_NVFP4" if is_routed_experts_path(path) => plan.nvfp4_experts = true,
            "FP8" if is_ngram_table_path(path) => plan.fp8_ngram_table = true,
            "NVFP4" | "W4A16_NVFP4" => {
                return Err(format!(
                    "Qwen4-Exp ModelOpt layer {path} is {layer_algo}, but only the routed \
                     experts (`model.language_model.layers.N.mlp.experts`) load as NVFP4"
                ));
            }
            "FP8" => {
                return Err(format!(
                    "Qwen4-Exp ModelOpt layer {path} is FP8, but only the PLE n-gram table \
                     (`...ple.ple_embedding.ngram_embedding`) loads as per-tensor FP8"
                ));
            }
            other => {
                return Err(format!(
                    "Qwen4-Exp ModelOpt layer {path} uses quant_algo {other:?}, which this model \
                     family does not load; only NVFP4 routed experts and an FP8 n-gram table do"
                ));
            }
        }
    }
    Ok(Some(plan))
}

/// `full_config` with the NVFP4 `quantization` default merged in, for
/// resolving the text config: the repacked experts load at `group_size: 16,
/// bits: 4`, and every dense module still loads dense because it carries no
/// `.scales`. An explicit `quantization` block wins. The converted n-gram
/// shards get their own pair afterwards ([`assign_ngram_shard_quantization`]).
pub fn text_config_source(
    full_config: &Value,
    plan: ModelOptPlan,
) -> Result<Cow<'_, Value>, String> {
    if !plan.nvfp4_experts {
        return Ok(Cow::Borrowed(full_config));
    }
    let mut merged = full_config.clone();
    merge_quantization_block(
        &mut merged,
        json!({"group_size": NVFP4_PAIR.0, "bits": NVFP4_PAIR.1, "mode": "nvfp4"}),
    )?;
    Ok(Cow::Owned(merged))
}

/// Give every n-gram table part the FP8 pass converted (a
/// `...ngram_embedding.{part}.scales` key in `keys`: row shards
/// `shards.{k}` or per-head tables `{h}`, the parts
/// [`super::fp8::convert_ngram_tables`] requantizes) the `mxfp8` pair, so
/// the table reads its rows at 8 bits under the experts' NVFP4 default. On
/// this route the checkpoint's table is FP8, so every `.scales` under it was
/// written by that pass.
///
/// Used by: `load_qwen4_exp_vlm`, after sanitize.
pub fn assign_ngram_shard_quantization<'a>(
    table: &mut QuantizationTable,
    keys: impl Iterator<Item = &'a str>,
) {
    for key in keys {
        if let Some(module) = key.strip_suffix(".scales")
            && module.contains(".ngram_embedding.")
        {
            table.set(module, MXFP8_PAIR);
        }
    }
}

/// Refuse the NVFP4 load route that converts to affine 4-bit, before any
/// plane is converted: the stacked experts hand the declared `(16, 4)` pair
/// to `gather_qmm` with no shape reconciliation, so an affine plane would be
/// read at the wrong layout. `first_module` is the first expert projection
/// the route would convert, named in the refusal.
fn require_native_route(targets_affine: bool, first_module: &str) -> Result<(), String> {
    if targets_affine {
        return Err(format!(
            "Qwen4-Exp ModelOpt NVFP4 expert {first_module} (and every other routed expert) \
             loads only as native NVFP4 (group_size 16, 4 bits), but the NVFP4 load route here \
             converts to affine 4-bit: unset MLXCEL_NVFP4_DENSE_REPACK (or also set \
             MLXCEL_NVFP4_NATIVE_REPACK=1), or run on a backend with a native NVFP4 kernel \
             (Metal or CUDA)"
        ));
    }
    Ok(())
}

/// Refuse an expert triplet whose source layout the shared repack would
/// misread. On the native routes the repack keeps its historical, looser
/// checks: a block-scale tensor with the right element count but the wrong
/// shape (transposed, say) misses the device transcode, and the host
/// transcode then reads it row-major into planes of the right shape. The
/// stacked experts would load with wrong weights and pass every later check,
/// so the layout is checked here first. A triplet missing its block scales is
/// refused by the repack itself. One missing its packed weight is skipped by
/// the repack and refused as "not repacked" after it.
fn check_triplet_layout(text: &WeightMap, module: &str) -> Result<(), String> {
    let (Some(weight), Some(scale), Some(scale2)) = (
        text.get(&format!("{module}.weight")),
        text.get(&format!("{module}.weight_scale")),
        text.get(&format!("{module}.weight_scale_2")),
    ) else {
        return Ok(());
    };
    let block_bytes = NVFP4_PAIR.0 / 2;
    let weight_shape = mlxcel_core::array_shape(weight);
    let weight_dtype = mlxcel_core::array_dtype(weight);
    let scale_shape = mlxcel_core::array_shape(scale);
    let scale_dtype = mlxcel_core::array_dtype(scale);
    let problem = match weight_shape[..] {
        _ if weight_dtype != dtype::UINT8 => Some(format!(
            "its weight has dtype {weight_dtype}, not packed uint8 E2M1 codes"
        )),
        [out, packed] if out > 0 && packed > 0 && packed % block_bytes == 0 => {
            let expected = [out, packed / block_bytes];
            if scale_shape != expected {
                Some(format!(
                    "its weight_scale has shape {scale_shape:?}, but a weight of shape \
                     {weight_shape:?} needs {expected:?} (one scale per {} inputs)",
                    NVFP4_PAIR.0
                ))
            } else if !matches!(
                scale_dtype,
                dtype::UINT8 | dtype::FLOAT16 | dtype::BFLOAT16 | dtype::FLOAT32
            ) {
                Some(format!(
                    "its weight_scale has dtype {scale_dtype}, not E4M3 bytes or a float"
                ))
            } else if mlxcel_core::array_size(scale2) != 1 {
                Some(format!(
                    "its weight_scale_2 has {} elements, not one per-tensor scale",
                    mlxcel_core::array_size(scale2)
                ))
            } else if !matches!(
                mlxcel_core::array_dtype(scale2),
                dtype::FLOAT16 | dtype::BFLOAT16 | dtype::FLOAT32
            ) {
                // The repack casts the tensor scale numerically, so E4M3 bytes
                // (the `uint8` MLX hands an F8 tensor back as) or an integer
                // would be read as the values 0..255.
                Some(format!(
                    "its weight_scale_2 has dtype {}, not a float",
                    mlxcel_core::array_dtype(scale2)
                ))
            } else {
                None
            }
        }
        _ => Some(format!(
            "its weight has shape {weight_shape:?}, not [out, in / 2] with in a multiple of {}",
            NVFP4_PAIR.0
        )),
    };
    match problem {
        None => Ok(()),
        Some(problem) => Err(format!(
            "Qwen4-Exp ModelOpt NVFP4 expert {module} cannot be repacked: {problem}"
        )),
    }
}

/// Repack the routed experts' ModelOpt NVFP4 triplets in `text` (canonical
/// keys) into per-expert MLX `nvfp4` planes with a `global_scale` each, ready
/// for [`super::sanitize`]'s stacking.
///
/// The decode itself is the shared triplet repack. Around it this refuses,
/// by tensor name, what the Qwen4 experts cannot run: a triplet outside the
/// routed experts (the dense loaders would read it at the experts' pair with
/// its tensor scale dropped), a route that yields affine planes (the stacked
/// experts hand the declared `(16, 4)` pair to `gather_qmm` unreconciled),
/// and an expert the repack skipped. The per-expert `input_scale` is dropped:
/// it calibrates FP4 activations, which the Qwen4 MoE does not quantize.
///
/// Used by: [`super::sanitize::sanitize_weights_with`].
pub(crate) fn repack_expert_triplets(text: &mut WeightMap) -> Result<(), String> {
    let mut modules: Vec<String> = Vec::new();
    let mut triplets: Vec<&String> = text
        .keys()
        .filter(|key| key.ends_with(".weight_scale_2"))
        .collect();
    triplets.sort();
    for key in triplets {
        match routed_expert_tensor(key) {
            Some((module, _)) => modules.push(module.to_string()),
            None => {
                return Err(format!(
                    "Qwen4-Exp checkpoint stores a ModelOpt NVFP4 tensor outside the routed \
                     experts ({key}); only `model.layers.N.mlp.experts.E.{{gate,up,down}}_proj` \
                     loads as NVFP4"
                ));
            }
        }
    }
    let Some(first_module) = modules.first() else {
        return Ok(());
    };
    require_native_route(
        crate::models::sanitize::nvfp4_repack_targets_affine()?,
        first_module,
    )?;
    for module in &modules {
        check_triplet_layout(text, module)?;
    }

    let started = std::time::Instant::now();
    crate::models::sanitize::repack_nvfp4_weights_to_quantized(text, None)?;
    text.retain(|key, _| !routed_expert_tensor(key).is_some_and(|(_, leaf)| leaf == "input_scale"));
    for module in &modules {
        let weight = text.get(&format!("{module}.weight"));
        let scales = text.get(&format!("{module}.scales"));
        let (Some(weight), Some(scales)) = (weight, scales) else {
            return Err(format!(
                "Qwen4-Exp ModelOpt NVFP4 expert {module} was not repacked: its packed weight \
                 or its weight_scale is missing or in a layout the NVFP4 repack does not read"
            ));
        };
        if text.contains_key(&format!("{module}.biases"))
            || mlxcel_core::array_dtype(scales) != dtype::UINT8
            || mlxcel_core::array_dtype(weight) != dtype::UINT32
        {
            return Err(format!(
                "Qwen4-Exp ModelOpt NVFP4 expert {module} was repacked to an affine plane; the \
                 stacked experts run only native NVFP4 (group_size 16, 4 bits). Unset \
                 MLXCEL_NVFP4_DENSE_REPACK, or run on a backend with a native NVFP4 kernel"
            ));
        }
    }
    tracing::info!(
        planes = modules.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "Qwen4-Exp ModelOpt NVFP4 expert triplets repacked to native nvfp4 planes"
    );
    Ok(())
}

/// The ModelOpt NVFP4 tensor scale of every expert
/// (`{prefix}.experts.{e}.{projection}.global_scale`, left by the triplet
/// repack) -> `{prefix}.switch_mlp.{projection}.inv_global_scale`, the
/// `[num_experts]` multiplier the block-float `SwitchLinear` applies to each
/// routed expert's output. Every expert must carry one once expert 0 does. A
/// no-op when expert 0 has none (the dense-native repack folds the scale
/// into the plane).
///
/// Used by: [`super::sanitize`]'s expert stacking, on the ModelOpt route.
pub(super) fn stack_expert_global_scale(
    weights: &mut WeightMap,
    prefix: &str,
    projection: &str,
    num_experts: usize,
) -> Result<(), String> {
    const LEAF: &str = "global_scale";
    if !weights.contains_key(&format!("{prefix}.experts.0.{projection}.{LEAF}")) {
        return Ok(());
    }
    let parts = super::sanitize::take_expert_parts(weights, prefix, projection, LEAF, num_experts)?;
    let mut pointers: Vec<*const mlxcel_core::MlxArray> = Vec::with_capacity(parts.len());
    for (expert, part) in parts.iter().enumerate() {
        let part = part.as_ref().ok_or_else(|| {
            format!("Internal error: {prefix}.experts.{expert}.{projection}.{LEAF} is a null array")
        })?;
        pointers.push(part as *const mlxcel_core::MlxArray);
    }
    let (leaf, stacked) = crate::models::switch_layers::stack_expert_leaf(LEAF, &pointers);
    drop(parts);
    check_expert_global_scales(&stacked, prefix, projection, num_experts)?;
    weights.insert(format!("{prefix}.switch_mlp.{projection}.{leaf}"), stacked);
    Ok(())
}

/// Refuse a stacked tensor-scale vector that is not one finite, positive
/// scale per expert. The triplet checks cover only the experts that ship a
/// `weight_scale_2`; a `global_scale` the checkpoint already carries (or a
/// tensor scale of zero, infinity or NaN) would otherwise scale that
/// expert's output to nothing or to non-finite values with no load error.
/// One host read of `num_experts` floats per projection.
fn check_expert_global_scales(
    stacked: &mlxcel_core::MlxArray,
    prefix: &str,
    projection: &str,
    num_experts: usize,
) -> Result<(), String> {
    let values = mlxcel_core::astype(stacked, dtype::FLOAT32);
    mlxcel_core::eval(&values);
    let scales: Vec<f32> = mlxcel_core::array_to_raw_bytes(&values)
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    if scales.len() != num_experts {
        return Err(format!(
            "Qwen4-Exp ModelOpt NVFP4 experts {prefix}.experts.*.{projection} carry {} tensor \
             scales for {num_experts} experts; each expert needs exactly one",
            scales.len()
        ));
    }
    if let Some((expert, scale)) = scales
        .iter()
        .enumerate()
        .find(|(_, scale)| !(scale.is_finite() && **scale > 0.0))
    {
        return Err(format!(
            "Qwen4-Exp ModelOpt NVFP4 expert {prefix}.experts.{expert}.{projection} has tensor \
             scale {scale}; it must be finite and positive"
        ));
    }
    Ok(())
}

/// Refuse any per-expert tensor the stacking left behind (a `weight_scale`
/// with no `weight_scale_2`, a `global_scale` on an expert whose expert 0 has
/// none, an unknown sidecar): the model reads only the stacked `switch_mlp`
/// planes, so a leftover is a scale nothing applies.
///
/// Used by: [`super::sanitize::sanitize_weights_with`], after the expert
/// blocks are stacked.
pub(crate) fn refuse_unstacked_expert_tensors(text: &WeightMap) -> Result<(), String> {
    let mut left: Vec<&String> = text
        .keys()
        .filter(|key| is_numbered_expert_key(key))
        .collect();
    left.sort();
    match left.first() {
        None => Ok(()),
        Some(key) => Err(format!(
            "Qwen4-Exp ModelOpt checkpoint leaves the per-expert tensor {key} unstacked ({} in \
             all): no supported route consumes it, and loading without it would run the routed \
             experts at the wrong scale",
            left.len()
        )),
    }
}

#[cfg(test)]
#[path = "qwen4_exp_modelopt_tests.rs"]
mod tests;
