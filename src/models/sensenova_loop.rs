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

//! SenseNova-Loop (`model_type: sensenova_loop`,
//! `SenseNovaLoopForConditionalGeneration`): a Qwen3.5 VLM whose text decoder
//! is a looped transformer.
//!
//! The decoder keeps one set of weights per physical layer and runs them in
//! the order of an execution plan: `0..start`, then `start..end` repeated
//! `eval_count` times, then `end..n`. On SenseNova-Loop-9B that is 56 visits
//! over 32 layers. Every visit owns its own KV or GatedDeltaNet cache slot, so
//! the caches the engine sees are indexed by visit, not by physical layer.
//! Inside the `mhc` range the residual is carried as `streams` parallel
//! streams and routed by manifold-constrained hyper-connections
//! ([`crate::models::qwen3_5_mhc`]).
//!
//! This module parses and validates `loop_settings` and `mhc` and produces the
//! plan; [`crate::models::Qwen35Model`] runs it. The validation rules, their
//! order and the plan formula derive from `execution_plan` in
//! `modeling_sensenova_loop.py` shipped with sensenova/SenseNova-Loop-9B
//! (Copyright SenseNova, Apache License 2.0) and from mlx-vlm's
//! `mlx_vlm/models/sensenova_loop/config.py` (Blaizzy/mlx-vlm#2752, MIT
//! License). See `NOTICE`.
//!
//! [`MAX_LOOP_LAYERS`], [`MAX_EXECUTION_VISITS`] and [`MAX_MHC_ITERATIONS`]
//! are mlxcel-only resource limits on top of the reference rules: the config
//! is untrusted input read on load and on startup sizing, and an unbounded
//! layer count, loop count or Sinkhorn count would allocate or spin until the
//! process dies. They are generous against the 9B release (32 layers, 56
//! visits, 20 iterations). Every echoed config value is capped with
//! [`truncate_for_error`].

use serde_json::Value;

use crate::models::qwen3_5::{MAX_ERROR_VALUE_CHARS, truncate_for_error};

/// Most physical layers (`text_config.num_hidden_layers`) a config may
/// declare. mlxcel-only limit; the 9B release has 32.
pub const MAX_LOOP_LAYERS: usize = 1024;

/// Most visits an execution plan may hold. mlxcel-only limit; the 9B release
/// runs 56. Every visit owns a cache slot and a forward pass per token.
pub const MAX_EXECUTION_VISITS: usize = 4096;

/// Most Sinkhorn iterations (`mhc.iterations`). mlxcel-only limit; the 9B
/// release uses 20, and each iteration adds ops to every router call.
pub const MAX_MHC_ITERATIONS: usize = 1000;

/// The checkpoint's `model_type`.
pub const SENSENOVA_LOOP_MODEL_TYPE: &str = "sensenova_loop";

/// The training-only loop gate tensor the release ships; inference uses
/// `loop_settings.eval_count` instead, as the reference plan does.
pub(crate) const LOOP_GATE_KEYS: [&str; 2] = [
    "model.language_model.loop_gate.logits",
    "language_model.model.loop_gate.logits",
];

/// The refusal every speculative entry point returns for a looped or routed
/// Qwen 3.5 decoder: the verify and capture forwards walk physical layers and
/// bypass the mHC router.
pub const SENSENOVA_SPECULATIVE_REFUSAL: &str = "SenseNova Loop (sensenova_loop) does not support speculative decoding: \
     the Qwen 3.5 verify, capture and MTP paths run the physical layers once each and bypass the \
     mHC residual router, so they cannot reproduce the looped decoder. Omit \
     --draft-model / --draft-kind / --draft-block-size / --prompt-lookup to run classic decode.";

/// Manifold-constrained hyper-connection settings (`config.json::mhc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcSettings {
    /// First routed physical layer.
    pub start: usize,
    /// One past the last routed physical layer.
    pub end: usize,
    /// Residual streams (2 or 4).
    pub streams: usize,
    /// Sinkhorn iterations for the stream-mixing matrix.
    pub iterations: usize,
    /// When `true` the mixing matrix is the identity and the router carries
    /// only the `pre` / `post` gates.
    pub fixed_identity: bool,
    /// Scale on the collapsed branch input.
    pub pre_scale: f32,
}

impl MhcSettings {
    /// Rows of the router projection: `2n` gates plus `n * n` mixing logits
    /// unless the mix is fixed to the identity.
    pub fn router_rows(&self) -> usize {
        let n = self.streams;
        2 * n + if self.fixed_identity { 0 } else { n * n }
    }

    /// Whether physical layer `layer` is routed.
    pub fn contains(&self, layer: usize) -> bool {
        (self.start..self.end).contains(&layer)
    }
}

/// The validated loop structure of a SenseNova-Loop config.
#[derive(Debug, Clone, PartialEq)]
pub struct SenseNovaLoopPlan {
    /// Physical layer index of every visit, in execution order.
    pub plan: Vec<usize>,
    /// `true` for a visit whose physical layer is linear attention.
    pub visit_is_linear: Vec<bool>,
    /// The residual router settings, when the config declares `mhc`.
    pub mhc: Option<MhcSettings>,
}

impl SenseNovaLoopPlan {
    /// Full-attention visits, which each hold a KV cache.
    pub fn full_attention_visits(&self) -> usize {
        self.visit_is_linear
            .iter()
            .filter(|linear| !**linear)
            .count()
    }
}

/// Whether `full_config` (the whole `config.json`) is a SenseNova-Loop config.
pub fn is_sensenova_loop_config(full_config: &Value) -> bool {
    full_config.get("model_type").and_then(Value::as_str) == Some(SENSENOVA_LOOP_MODEL_TYPE)
}

/// Whether `key` names a router tensor, kept in float32 and never quantized.
///
/// Used by: the SenseNova loader's float32 cast, the bf16-to-f16 keep
/// predicate in `finish_vlm_weights_common`, and the quantized-router refusal.
pub fn is_mhc_key(key: &str) -> bool {
    key.contains(".mhc_attn.") || key.contains(".mhc_ffn.")
}

fn err(field: &str, detail: impl std::fmt::Display) -> String {
    format!("SenseNova Loop config: {field} {detail}")
}

/// An untrusted config value as an error message shows it, capped.
fn shown(value: &impl std::fmt::Display) -> String {
    truncate_for_error(&value.to_string(), MAX_ERROR_VALUE_CHARS)
}

/// A non-negative JSON integer. Floats (`2.0`), booleans and negative numbers
/// are refused, as the reference's `type(v) is not int` check refuses them.
fn int_field(object: &Value, field: &str, label: &str) -> Result<usize, String> {
    match object.get(field) {
        Some(value) => value
            .as_u64()
            .filter(|_| value.is_u64())
            .map(|v| v as usize)
            .ok_or_else(|| {
                err(
                    label,
                    format!("must be a non-negative integer, found {}", shown(value)),
                )
            }),
        None => Err(err(label, "is missing")),
    }
}

/// Physical layer kinds from `text_config.layer_types`, or from
/// `full_attention_interval` (default 4) when the list is absent, the same
/// default mlx-vlm's `TextConfig.__post_init__` applies.
fn physical_layer_is_linear(text: &Value, num_layers: usize) -> Result<Vec<bool>, String> {
    match text.get("layer_types") {
        Some(Value::Array(types)) => {
            if types.len() != num_layers {
                return Err(err(
                    "text_config.layer_types",
                    format!(
                        "has {} entries for num_hidden_layers {num_layers}",
                        types.len()
                    ),
                ));
            }
            types
                .iter()
                .enumerate()
                .map(|(i, kind)| match kind.as_str() {
                    Some("linear_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    _ => Err(err(
                        &format!("text_config.layer_types[{i}]"),
                        format!(
                            "must be \"full_attention\" or \"linear_attention\", found {}",
                            shown(kind)
                        ),
                    )),
                })
                .collect()
        }
        Some(other) => Err(err(
            "text_config.layer_types",
            format!("must be a list, found {}", shown(other)),
        )),
        None => {
            let interval = text
                .get("full_attention_interval")
                .and_then(Value::as_u64)
                .unwrap_or(4)
                .max(1) as usize;
            Ok((0..num_layers)
                .map(|i| !(i + 1).is_multiple_of(interval))
                .collect())
        }
    }
}

fn parse_mhc(
    mhc: &Value,
    num_layers: usize,
    loop_start: usize,
    loop_end: usize,
) -> Result<MhcSettings, String> {
    let object = mhc
        .as_object()
        .ok_or_else(|| err("mhc", format!("must be an object, found {}", shown(mhc))))?;
    const ALLOWED: [&str; 6] = [
        "start",
        "end",
        "streams",
        "iterations",
        "fixed_identity",
        "pre_scale",
    ];
    let start = int_field(mhc, "start", "mhc.start")?;
    let end = int_field(mhc, "end", "mhc.end")?;
    let streams = int_field(mhc, "streams", "mhc.streams")?;
    let iterations = int_field(mhc, "iterations", "mhc.iterations")?;
    if !(start < end && end <= num_layers) {
        return Err(err(
            "mhc.start/mhc.end",
            format!("must satisfy 0 <= start < end <= {num_layers}, found [{start}, {end})"),
        ));
    }
    if streams != 2 && streams != 4 {
        return Err(err(
            "mhc.streams",
            format!("must be 2 or 4, found {streams}"),
        ));
    }
    if !(1..=MAX_MHC_ITERATIONS).contains(&iterations) {
        return Err(err(
            "mhc.iterations",
            format!("must be in 1..={MAX_MHC_ITERATIONS}, found {iterations}"),
        ));
    }
    let fixed_identity = match mhc.get("fixed_identity") {
        Some(Value::Bool(flag)) => *flag,
        other => {
            return Err(err(
                "mhc.fixed_identity",
                format!(
                    "must be a boolean, found {}",
                    other.map_or("nothing".to_string(), shown)
                ),
            ));
        }
    };
    let pre_scale = match mhc.get("pre_scale") {
        None => 1.0,
        Some(value) => match value.as_f64() {
            // Checked again after the f32 narrowing: a finite f64 above
            // f32::MAX becomes inf and a tiny positive one becomes 0.
            Some(scale)
                if value.is_number()
                    && scale.is_finite()
                    && scale > 0.0
                    && (scale as f32).is_finite()
                    && scale as f32 > 0.0 =>
            {
                scale as f32
            }
            _ => {
                return Err(err(
                    "mhc.pre_scale",
                    format!(
                        "must be a finite positive number representable as f32, found {}",
                        shown(value)
                    ),
                ));
            }
        },
    };
    if let Some(unknown) = object.keys().find(|key| !ALLOWED.contains(&key.as_str())) {
        return Err(err(
            "mhc",
            format!("has an unknown field {}", shown(&format!("{unknown:?}"))),
        ));
    }
    let phases = [0, loop_start, loop_end, num_layers];
    if !phases
        .windows(2)
        .any(|phase| phase[0] <= start && end <= phase[1])
    {
        return Err(err(
            "mhc.start/mhc.end",
            format!(
                "range [{start}, {end}) crosses a loop phase boundary (phases [0, {loop_start}), \
                 [{loop_start}, {loop_end}), [{loop_end}, {num_layers}))"
            ),
        ));
    }
    Ok(MhcSettings {
        start,
        end,
        streams,
        iterations,
        fixed_identity,
        pre_scale,
    })
}

/// Validate `loop_settings` and `mhc` and build the execution plan.
///
/// `full_config` is the whole `config.json`. Every refusal names the field and
/// the value it found.
///
/// Used by: the SenseNova loader, the memory estimate's visit view, and the
/// unit tests.
pub fn parse_loop_plan(full_config: &Value) -> Result<SenseNovaLoopPlan, String> {
    let text = full_config
        .get("text_config")
        .filter(|text| text.is_object())
        .ok_or_else(|| err("text_config", "is missing or not an object"))?;
    let num_layers = int_field(text, "num_hidden_layers", "text_config.num_hidden_layers")?;
    if num_layers > MAX_LOOP_LAYERS {
        return Err(err(
            "text_config.num_hidden_layers",
            format!("must be at most {MAX_LOOP_LAYERS}, found {num_layers}"),
        ));
    }
    let loop_settings = match full_config.get("loop_settings") {
        Some(value) if value.is_object() => value,
        Some(value) => {
            return Err(err(
                "loop_settings",
                format!("must be an object, found {}", shown(value)),
            ));
        }
        None => return Err(err("loop_settings", "is missing")),
    };
    let start = int_field(loop_settings, "start", "loop_settings.start")?;
    let end = int_field(loop_settings, "end", "loop_settings.end")?;
    let eval_count = int_field(loop_settings, "eval_count", "loop_settings.eval_count")?;
    if !(start < end && end <= num_layers) {
        return Err(err(
            "loop_settings.start/loop_settings.end",
            format!("must satisfy 0 <= start < end <= {num_layers}, found [{start}, {end})"),
        ));
    }
    if eval_count < 1 {
        return Err(err(
            "loop_settings.eval_count",
            format!("must be at least 1, found {eval_count}"),
        ));
    }
    let counts = loop_settings.get("counts");
    let fixed_count = counts.and_then(Value::as_array).is_some_and(|counts| {
        counts.len() == 1 && counts[0].is_u64() && counts[0].as_u64() == Some(eval_count as u64)
    });
    if !fixed_count {
        return Err(err(
            "loop_settings.counts",
            format!(
                "must be [eval_count] = [{eval_count}] (variable-count loops are unsupported), \
                 found {}",
                counts.map_or("nothing".to_string(), shown)
            ),
        ));
    }
    // start < end <= num_layers holds, so the subtractions cannot underflow.
    let visits = (end - start)
        .checked_mul(eval_count)
        .and_then(|looped| looped.checked_add(start + (num_layers - end)))
        .filter(|visits| *visits <= MAX_EXECUTION_VISITS)
        .ok_or_else(|| {
            err(
                "loop_settings.eval_count",
                format!(
                    "{eval_count} over [{start}, {end}) exceeds the limit of \
                     {MAX_EXECUTION_VISITS} execution visits"
                ),
            )
        })?;
    let layer_is_linear = physical_layer_is_linear(text, num_layers)?;
    if layer_is_linear.iter().all(|linear| *linear) {
        return Err(err(
            "text_config.layer_types",
            "declares no full_attention layer; one is required for sequence-length tracking",
        ));
    }
    let mhc = match full_config.get("mhc") {
        None | Some(Value::Null) => None,
        Some(mhc) => Some(parse_mhc(mhc, num_layers, start, end)?),
    };

    let mut plan: Vec<usize> = Vec::with_capacity(visits);
    plan.extend(0..start);
    for _ in 0..eval_count {
        plan.extend(start..end);
    }
    plan.extend(end..num_layers);
    let visit_is_linear = plan.iter().map(|&layer| layer_is_linear[layer]).collect();
    Ok(SenseNovaLoopPlan {
        plan,
        visit_is_linear,
        mhc,
    })
}

/// The SenseNova sanitize step on the text weights the Qwen 3.5 VLM split
/// produced (keys under `model.`): drop the training-only loop gate and cast
/// every router tensor to float32, directly from its stored dtype (bf16 is
/// never routed through f16). A quantized router is a named error.
///
/// Used by: `loading::vlm_qwen::load_sensenova_loop_vlm`.
pub(crate) fn prepare_text_weights(
    weights: &mut mlxcel_core::weights::WeightMap,
) -> Result<(), String> {
    weights.remove("model.loop_gate.logits");
    for key in LOOP_GATE_KEYS {
        weights.remove(key);
    }
    let mut router_keys: Vec<String> = weights
        .keys()
        .filter(|key| is_mhc_key(key))
        .cloned()
        .collect();
    router_keys.sort();
    for key in router_keys {
        if key.ends_with(".scales") || key.ends_with(".biases") {
            return Err(format!(
                "SenseNova Loop: {key} is a quantization sidecar of an mHC router; the routers \
                 must stay float32 (reconvert with mhc_attn / mhc_ffn excluded from quantization)"
            ));
        }
        let tensor = &weights[&key];
        if mlxcel_core::array_dtype(tensor) != mlxcel_core::dtype::FLOAT32 {
            let cast = mlxcel_core::astype(tensor, mlxcel_core::dtype::FLOAT32);
            weights.insert(key, cast);
        }
    }
    Ok(())
}

/// The decoder config as the KV estimate should see it: one layer per visit,
/// typed by the visited layer, so the estimate counts 56 cache slots (14 of
/// them full-attention KV on SenseNova-Loop-9B) rather than 32 layers.
///
/// Returns `None` when `full_config` is not a SenseNova-Loop config or its
/// plan does not validate (the loader then refuses it with the reason).
///
/// Used by: `execution::kv_arch::estimate_kv_arch_inner`.
pub fn kv_visit_view(full_config: &Value) -> Option<Value> {
    if !is_sensenova_loop_config(full_config) {
        return None;
    }
    let plan = parse_loop_plan(full_config).ok()?;
    let mut text = full_config.get("text_config")?.clone();
    let object = text.as_object_mut()?;
    object.insert(
        "num_hidden_layers".to_string(),
        Value::from(plan.plan.len()),
    );
    object.remove("full_attention_interval");
    object.remove("layer_types");
    // The hybrid classifier counts `*` as an attention layer.
    let pattern: String = plan
        .visit_is_linear
        .iter()
        .map(|linear| if *linear { 'M' } else { '*' })
        .collect();
    object.insert("hybrid_override_pattern".to_string(), Value::from(pattern));
    Some(text)
}

/// Why a server or CLI configuration cannot run on SenseNova-Loop, or `None`.
///
/// Speculative decoding (any drafter), tensor parallelism and pipeline
/// parallelism all run the Qwen 3.5 decoder over its physical layers and are
/// refused rather than run without the loop and the router.
///
/// Used by: `mlxcel generate`'s draft dispatch and the server startup guard.
pub fn unsupported_runtime_reason(
    speculative: bool,
    tensor_parallel: bool,
    pipeline_parallel: bool,
) -> Option<&'static str> {
    if speculative {
        return Some(SENSENOVA_SPECULATIVE_REFUSAL);
    }
    if tensor_parallel {
        return Some(
            "SenseNova Loop (sensenova_loop) does not support tensor-parallel inference: the \
             tensor-parallel Qwen 3.5 runtime runs the physical layers once each and has no mHC \
             router; use --tp-size 1",
        );
    }
    if pipeline_parallel {
        return Some(
            "SenseNova Loop (sensenova_loop) does not support pipeline-parallel inference: a \
             stage runs a contiguous range of physical layers, which cannot express the looped \
             execution plan; remove the --pp-* flags",
        );
    }
    None
}

#[cfg(test)]
#[path = "sensenova_loop_tests.rs"]
mod tests;
