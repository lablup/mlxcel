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

//! Gemma 4 text model implementation using mlxcel-core.
//!
//! Key features:
//! - Layer-type driven sliding/full attention
//! - Dual head dimensions (`head_dim` + `global_head_dim`)
//! - Partial RoPE on full-attention layers
//! - K-eq-V full-attention path for 26B/31B variants
//! - KV sharing for E-series models
//! - Per-layer input gating for E-series models
//! - Dense + MoE feed-forward paths
//! - Final logit softcapping

#[path = "gemma4_batched.rs"]
mod batched;
#[path = "gemma4_attention.rs"]
mod verify_attention;
#[path = "gemma4_verify_rows.rs"]
mod verify_rows;

pub(crate) use verify_rows::stack_prefilled_rows;

use crate::distributed::pipeline::LayerFilter;
use crate::distributed::pipeline::StageExecutionOutput;
use crate::distributed::pipeline::partial_loading::{
    drop_experts_outside_stage, filter_weight_map,
};
#[cfg(test)]
use crate::models::kv_snapshot::{self, KvSnapshotNames};
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain, mtp_exactness_gate,
};
use crate::models::speculative_exactness_diag as probe_trace;
use crate::models::switch_layers::{SwitchLinear, gather_sort};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, PagedSlidingKVCache, SequenceId,
};
use mlxcel_core::gemma4_layout::Gemma4Geometry;
#[cfg(test)]
use mlxcel_core::generate::ModelStateSnapshot;
use mlxcel_core::generate::{LanguageModel, RowSelection, select_rows};
use mlxcel_core::layers::{
    FusedQKVLinear, KVCache, RMSNorm, RotatingKVCache, SUPPORTED_AFFINE_BITS, UnifiedEmbedding,
    UnifiedLinear, compiled_gelu_mlp_fp16,
};
use mlxcel_core::utils::{
    create_causal_mask, create_causal_mask_with_left_padding, create_causal_mask_with_window,
    create_causal_mask_with_window_and_left_padding, create_sliding_window_prefill_mask,
    mask_stale_key_gap, pipeline_hint, slice_axis,
};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use mlxcel_model_spec::gemma4_moe::{self as gemma4_moe, Gemma4Moe};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QuantizationArgs {
    #[serde(default = "default_quant_group_size")]
    pub group_size: usize,
    #[serde(default = "default_quant_bits")]
    pub bits: usize,
    #[serde(default, flatten)]
    pub overrides: HashMap<String, serde_json::Value>,
}

fn default_quant_group_size() -> usize {
    64
}

fn default_quant_bits() -> usize {
    4
}

/// Validates a per-module override's `group_size` value, returning an
/// actionable reason string when it is not a positive integer.
fn validate_override_group_size(raw: &serde_json::Value) -> Result<i32, String> {
    let Some(group_size) = raw.as_u64() else {
        return Err(format!("must be a positive integer, got {raw}"));
    };
    if group_size == 0 {
        return Err("must be a positive integer, got 0".to_string());
    }
    i32::try_from(group_size).map_err(|_| format!("overflows a 32-bit group size ({group_size})"))
}

/// Validates a per-module override's `bits` value, returning an actionable
/// reason string when it is not an integer or not a supported bit width.
///
/// Checks against `mlxcel_core::layers::SUPPORTED_AFFINE_BITS`, the single
/// definition of the set (PR #1778 review): this used to keep its own
/// `SUPPORTED_OVERRIDE_BITS` copy of the same six literals, which could drift
/// from the shared constant with no compiler warning either way.
fn validate_override_bits(raw: &serde_json::Value) -> Result<i32, String> {
    let Some(bits) = raw.as_u64() else {
        return Err(format!("must be a positive integer, got {raw}"));
    };
    match i32::try_from(bits) {
        Ok(bits) if SUPPORTED_AFFINE_BITS.contains(&bits) => Ok(bits),
        _ => Err(format!(
            "must be one of {{2, 3, 4, 5, 6, 8}} bits, got {bits}"
        )),
    }
}

impl QuantizationArgs {
    /// Resolves the quantization parameters for the module weight registered
    /// under `prefix`, applying a per-module override when one is present.
    ///
    /// `overrides` is the flattened remainder of the parent `quantization`
    /// object (everything besides the well-known root `group_size` / `bits`
    /// pair, see PR #690). Only the entry keyed by the module's own `prefix`
    /// is consulted here, so unrelated metadata keys that legitimately live
    /// alongside per-module overrides (e.g. `mode`, `quant_method`,
    /// `quant_algo`, `config_groups`, all validated separately by
    /// `validate_quantization_scheme`) never collide with a real per-module
    /// lookup and are left untouched.
    ///
    /// A malformed override for an exact-matching `prefix` (a non-object
    /// value, or a `group_size`/`bits` field with the wrong type, a negative
    /// value, a zero group size, or an unsupported bit width) is diagnosed
    /// with an actionable `tracing::warn!` naming the offending key before
    /// falling back to the root defaults for that field, rather than
    /// silently mis-routing the load (issue #691).
    fn quant_params_for(&self, prefix: &str) -> QuantizationParams {
        // A dense projection requantized at load (`MLXCEL_DENSE_ATTN_QUANT`)
        // uses its new block-float layout whatever the checkpoint declares.
        if let Some((group_size, bits)) = crate::models::sanitize::dense_requantized_params(prefix)
        {
            return QuantizationParams { group_size, bits };
        }
        let mut params = QuantizationParams {
            group_size: self.group_size as i32,
            bits: self.bits as i32,
        };
        // A text-only mlx-lm export keys its overrides by the names it was
        // saved under (`model.layers.N...`), while the loader asks by the
        // multimodal names its weights were moved to
        // (`adopt_gemma4_language_model_prefix`, issue #2996).
        let Some(value) = self.overrides.get(prefix).or_else(|| {
            prefix
                .strip_prefix("language_model.")
                .and_then(|text_only| self.overrides.get(text_only))
        }) else {
            return params;
        };
        let Some(override_obj) = value.as_object() else {
            tracing::warn!(
                override_key = prefix,
                value = %value,
                "gemma4 per-module quantization override '{prefix}' is not an object \
                 (found {value}); falling back to root defaults (group_size={}, bits={})",
                self.group_size,
                self.bits
            );
            return params;
        };
        if let Some(raw) = override_obj.get("group_size") {
            match validate_override_group_size(raw) {
                Ok(group_size) => params.group_size = group_size,
                Err(reason) => tracing::warn!(
                    override_key = prefix,
                    reason = %reason,
                    "gemma4 per-module quantization override '{prefix}.group_size' is \
                     malformed: {reason}; falling back to root group_size={}",
                    self.group_size
                ),
            }
        }
        if let Some(raw) = override_obj.get("bits") {
            match validate_override_bits(raw) {
                Ok(bits) => params.bits = bits,
                Err(reason) => tracing::warn!(
                    override_key = prefix,
                    reason = %reason,
                    "gemma4 per-module quantization override '{prefix}.bits' is malformed: \
                     {reason}; falling back to root bits={}",
                    self.bits
                ),
            }
        }
        params
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuantizationParams {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,
    /// Upstream Gemma 4 (post-commit bb91e23 on mlx-vlm main) marks
    /// full-attention layers with `rope_type: "proportional"`, whose exponents
    /// are normalized by the FULL head dimension (`head_dim`) rather than the
    /// rotated-only slice. `"default"` means the usual
    /// `nn.RoPE(dims = head_dim * partial_rotary_factor)` path.
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_rope_theta() -> f32 {
    mlxcel_core::gemma4_layout::DEFAULT_ROPE_THETA as f32
}

fn default_partial_rotary_factor() -> f32 {
    mlxcel_core::gemma4_layout::DEFAULT_PARTIAL_ROTARY_FACTOR as f32
}

fn default_rope_type() -> String {
    mlxcel_core::gemma4_layout::ROPE_TYPE_DEFAULT.to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub global_head_dim: Option<usize>,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub vocab_size_per_layer_input: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub num_global_key_value_heads: Option<usize>,
    #[serde(default)]
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub hidden_size_per_layer_input: usize,
    #[serde(default)]
    pub rope_traditional: bool,
    pub rope_parameters: HashMap<String, RopeParameters>,
    pub sliding_window: usize,
    #[serde(default)]
    pub sliding_window_pattern: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    /// Gemma 4 blockwise bidirectional attention selector.
    ///
    /// When set to `"vision"` (the `gemma4_unified` 12B and the `gemma4` 31B
    /// and 26B-A4B checkpoints), image/video token spans attend
    /// bidirectionally *within each contiguous span* during prefill on the
    /// sliding-attention layers, while everything else stays causal/windowed
    /// (issue #4273). `None`/absent (E2B, E4B and text-only exports)
    /// preserves the standard fully-causal behaviour. The blockwise overlay
    /// itself is driven by the `bidirectional_block_ids` argument passed into
    /// [`Gemma4TextModel::forward_with_speculative_sinks`]; this flag only
    /// records the checkpoint's intent.
    #[serde(default)]
    pub use_bidirectional_attention: Option<String>,
    #[serde(default)]
    pub enable_moe_block: bool,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub top_k_experts: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    pub layer_types: Vec<String>,
    /// The full-attention layers' shapes as transformers 5.15+ writes them:
    /// `{"<layer index>": {"head_dim": H, "num_key_value_heads": K}}`, in
    /// place of `global_head_dim` / `num_global_key_value_heads`
    /// (Blaizzy/mlx-vlm#2719). Folded into those two fields by
    /// [`TextConfig::apply_per_layer_config`], which every parse site calls;
    /// its presence also selects the global KV-head count for full-attention
    /// layers ([`TextConfig::num_kv_heads_for_layer`]).
    #[serde(default)]
    pub per_layer_config: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    pub quantization: Option<QuantizationArgs>,
}

impl TextConfig {
    /// Overwrite `global_head_dim` and `num_global_key_value_heads` with the
    /// shape `per_layer_config` gives the full-attention layers. A config
    /// without the block is left exactly as parsed.
    ///
    /// Port of `apply_per_layer_config` in
    /// <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/config.py>
    /// (Blaizzy/mlx-vlm#2719); the rules and the error texts are in
    /// [`mlxcel_core::gemma4_per_layer`]. Idempotent, so a config that is
    /// serialized and parsed again resolves to the same shape.
    ///
    /// Used by: [`ModelArgs::text_args`] and [`ModelArgs::validate_text_config`]
    /// (Gemma 4 text, VLM, Unified, tensor-parallel), DiffusionGemma
    /// (`diffusion_gemma::ModelArgs::text_args`) and the tensor-parallel
    /// batching probe (`gemma4_force_no_batch`).
    pub(crate) fn apply_per_layer_config(&mut self) -> Result<(), String> {
        let layer_types: Vec<&str> = self.layer_types.iter().map(String::as_str).collect();
        let resolved =
            mlxcel_core::gemma4_per_layer::gemma4_global_attention_from_per_layer_config(
                self.per_layer_config.as_ref(),
                &layer_types,
                self.head_dim,
                self.num_key_value_heads,
            )?;
        if let Some((head_dim, kv_heads)) = resolved {
            self.global_head_dim = Some(head_dim);
            self.num_global_key_value_heads = Some(kv_heads);
        }
        Ok(())
    }

    /// Refuse a `layer_types` list that does not name every layer, by the rule
    /// the OpenXLA reader applies
    /// ([`mlxcel_model_spec::kv_sharing::check_layer_types_len`]).
    ///
    /// Used by: [`ModelArgs::validate_text_config`] and DiffusionGemma
    /// (`diffusion_gemma::ModelArgs::text_args`).
    pub(crate) fn check_layer_count(&self) -> Result<(), String> {
        mlxcel_model_spec::kv_sharing::check_layer_types_len(
            "Gemma 4",
            self.layer_types.len(),
            self.num_hidden_layers,
        )
    }

    /// Restate `per_layer_config` as one entry per full-attention layer
    /// carrying the current `global_head_dim` / `num_global_key_value_heads`.
    /// A config without the block is left alone.
    ///
    /// For a caller that edits the resolved shape and serializes the config
    /// again: without this, the next parse would re-apply the checkpoint's
    /// original entries over the edit.
    ///
    /// Used by: the tensor-parallel Gemma 4 runtime (`local_gemma4_args`),
    /// which divides the KV-head counts by the rank count.
    pub(crate) fn restate_per_layer_config(&mut self) {
        if self.per_layer_config.is_none() {
            return;
        }
        let head_dim = self.global_head_dim.unwrap_or(self.head_dim);
        let kv_heads = self
            .num_global_key_value_heads
            .unwrap_or(self.num_key_value_heads);
        let restated = self
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, layer_type)| layer_type.as_str() == "full_attention")
            .map(|(layer, _)| {
                (
                    layer.to_string(),
                    serde_json::json!({
                        "head_dim": head_dim,
                        "num_key_value_heads": kv_heads,
                    }),
                )
            })
            .collect();
        self.per_layer_config = Some(restated);
    }

    /// Whether MTP verify must reproduce classic decode one query row at a
    /// time, which restricts it to B=1 linear blocks on rotating-buffered
    /// caches. The 31B policy is unchanged on every backend; 12B is enabled
    /// by the existing CUDA policy or the measured active Metal path. Buffered
    /// chronological keys and batched full attention do not reproduce
    /// classic decode's physical-ring reduction and maskless M=1 dispatch.
    /// The 26B A4B geometry (16 / 8 / 2 heads) joins on the active Metal path:
    /// once its routed experts run per position, the batched block's
    /// attention is what still parts from the chain (issue #3418,
    /// `docs/benchmark_results/speculative-exactness-followup-m3ultra-2026-11-25.md`).
    /// The 12B Metal localization and staged correction are recorded in
    /// `docs/benchmark_results/versions/v0.8.0.md#gemma4-12b-mtp-exactness-m1-ultra-2026-10-15`.
    pub(crate) fn mtp_requires_linear_singleton(&self) -> bool {
        self.mtp_requires_linear_singleton_on(
            mlxcel_core::cuda_is_available(),
            mlxcel_core::metal_is_available(),
            mlxcel_core::default_device_is_gpu(),
        )
    }

    /// Keep the established CUDA policy and add only the measured active
    /// Metal path. Metal availability alone would also widen CPU-selected
    /// execution on a Mac; other GPU backends (including ROCm) stay unchanged.
    pub(crate) fn mtp_requires_linear_singleton_on(
        &self,
        cuda_available: bool,
        metal_available: bool,
        default_is_gpu: bool,
    ) -> bool {
        let geometry = |heads, kv_heads, global_kv_heads| {
            self.num_attention_heads == heads
                && self.num_key_value_heads == kv_heads
                && self.num_global_key_value_heads == Some(global_kv_heads)
                && self.head_dim == 256
                && self.global_head_dim == Some(512)
        };
        // 26B A4B (16 / 8 / 2 heads): measured on Metal only (issue #3418).
        // With the routed experts split per position, the narrow-kernel
        // divergence moved to the attention output of the batched block.
        geometry(32, 16, 4)
            || ((cuda_available || (metal_available && default_is_gpu)) && geometry(16, 8, 1))
            || (metal_available && default_is_gpu && geometry(16, 8, 2))
    }

    pub(crate) fn mtp_probe_prompt_lengths(&self) -> Vec<usize> {
        // Preserve the original three short draws for other Gemma variants.
        // The long buffered draw validates the measured 31B and 12B corrections.
        // Through the shared plan, so `MLXCEL_MTP_PROBE_LONG_CONTEXT` moves
        // this family's long draw like every other's (#3409).
        let long = self
            .mtp_requires_linear_singleton()
            .then(|| self.sliding_window.saturating_add(32).min(1536));
        crate::models::speculative_exactness_draws::prompt_lengths(8, 3, long)
    }

    fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size as i32)
            .unwrap_or(64)
    }

    fn bits(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.bits as i32)
            .unwrap_or(4)
    }

    pub(crate) fn quant_params_for(&self, prefix: &str) -> QuantizationParams {
        if let Some((group_size, bits)) = crate::models::sanitize::dense_requantized_params(prefix)
        {
            return QuantizationParams { group_size, bits };
        }
        self.quantization
            .as_ref()
            .map(|q| q.quant_params_for(prefix))
            .unwrap_or(QuantizationParams {
                group_size: self.group_size(),
                bits: self.bits(),
            })
    }

    /// The geometry fields as the shared per-layer rules read them
    /// ([`mlxcel_core::gemma4_layout`]). The OpenXLA emitter builds the same
    /// view from `config.json`, so both backends resolve one layer table
    /// (#4199). Call after [`Self::apply_per_layer_config`].
    pub(crate) fn geometry(&self) -> Gemma4Geometry<'_, String> {
        Gemma4Geometry {
            layer_types: &self.layer_types,
            head_dim: self.head_dim,
            global_head_dim: self.global_head_dim,
            num_key_value_heads: self.num_key_value_heads,
            num_global_key_value_heads: self.num_global_key_value_heads,
            attention_k_eq_v: self.attention_k_eq_v,
            has_per_layer_config: self.per_layer_config.is_some(),
            num_kv_shared_layers: self.num_kv_shared_layers,
            sliding_window: self.sliding_window,
            intermediate_size: self.intermediate_size,
            use_double_wide_mlp: self.use_double_wide_mlp,
        }
    }

    fn first_kv_shared_layer_idx(&self) -> usize {
        self.geometry().first_kv_shared_layer_idx()
    }

    fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        self.geometry().is_kv_shared_layer(layer_idx)
    }

    fn layer_type(&self, layer_idx: usize) -> &str {
        self.layer_types[layer_idx].as_str()
    }

    /// Whether the checkpoint requests blockwise bidirectional attention over
    /// vision token spans (the `"vision"` mode). Used by the Gemma 4 VLM and
    /// Gemma 4 Unified runtimes to decide whether to build the `same_block`
    /// overlay during image/video prefill.
    pub fn uses_bidirectional_vision_attention(&self) -> bool {
        self.use_bidirectional_attention.as_deref() == Some("vision")
    }

    fn head_dim_for_layer(&self, layer_idx: usize) -> i32 {
        self.geometry().head_dim_for_layer(layer_idx) as i32
    }

    /// A full-attention layer takes `num_global_key_value_heads` when
    /// `attention_k_eq_v` is set or the config carried `per_layer_config`
    /// (upstream `Attention.__init__`, Blaizzy/mlx-vlm#2719); otherwise, and
    /// on every sliding layer, the base `num_key_value_heads`. The rule is
    /// [`Gemma4Geometry::num_kv_heads_for_layer`].
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> i32 {
        self.geometry().num_kv_heads_for_layer(layer_idx) as i32
    }

    fn rope_params_for_layer(&self, layer_idx: usize) -> RopeParameters {
        self.rope_parameters
            .get(self.geometry().rope_key(layer_idx))
            .cloned()
            .unwrap_or(RopeParameters {
                rope_theta: default_rope_theta(),
                partial_rotary_factor: default_partial_rotary_factor(),
                rope_type: default_rope_type(),
            })
    }

    fn mlp_intermediate_size(&self, layer_idx: usize) -> Result<usize, String> {
        self.geometry().mlp_intermediate_size(layer_idx)
    }
}

pub type RootQuantization = QuantizationArgs;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub text_config: serde_json::Value,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization: Option<RootQuantization>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

impl ModelArgs {
    /// The parsed `text_config`, with `per_layer_config` already applied.
    ///
    /// Panics on a `text_config` that does not parse or whose
    /// `per_layer_config` is not one this model can represent. A loader
    /// calls [`Self::validate_text_config`] first, so a bad checkpoint is a
    /// load error rather than a panic here.
    pub fn text_args(&self) -> TextConfig {
        let mut config: TextConfig =
            serde_json::from_value(self.text_config.clone()).expect("Failed to parse text_config");
        config
            .apply_per_layer_config()
            .expect("Failed to apply per_layer_config");
        if config.quantization.is_none()
            && let Some(ref q) = self.quantization
        {
            config.quantization = Some(q.clone());
        }
        if config.quantization.is_none()
            && let Some(ref quantization_config) = self.quantization_config
        {
            let root = serde_json::json!({ "quantization_config": quantization_config });
            config.quantization = Some(QuantizationArgs {
                group_size: super::sanitize::gemma4_configured_group_size(Some(&root)) as usize,
                bits: super::sanitize::gemma4_configured_bits(Some(&root)) as usize,
                overrides: HashMap::new(),
            });
        }
        config
    }

    /// Check what [`Self::text_args`] would panic on: a `text_config` that
    /// does not parse, or a `per_layer_config` this model cannot represent
    /// (the upstream message, see [`TextConfig::apply_per_layer_config`]).
    /// Also refuses a `layer_types` list that does not name every layer.
    ///
    /// Used by: `Gemma4Model::load`, `Gemma4Model::from_weights`,
    /// `Gemma4StageModel::from_filtered_weights`, the Gemma 4 VLM and
    /// Unified loaders, and the tensor-parallel Gemma 4 runtime, each right
    /// after parsing `config.json`.
    pub fn validate_text_config(&self) -> Result<(), String> {
        let mut config: TextConfig = serde_json::from_value(self.text_config.clone())
            .map_err(|e| format!("Failed to parse text_config: {e}"))?;
        config.check_layer_count()?;
        config.apply_per_layer_config()?;
        // The MoE block's required fields (#4233), from the spec copy the
        // OpenXLA reader uses too.
        Gemma4Moe::from_fields(
            config.enable_moe_block,
            config.num_experts,
            config.top_k_experts,
            config.moe_intermediate_size,
        )?;
        Ok(())
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        parse_eos_ids(self.eos_token_id.as_ref())
    }
}

pub(crate) fn parse_eos_ids(value: Option<&serde_json::Value>) -> Vec<i32> {
    match value {
        Some(serde_json::Value::Number(n)) => {
            n.as_i64().map(|v| vec![v as i32]).unwrap_or_default()
        }
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_i64().map(|n| n as i32))
            .collect(),
        _ => Vec::new(),
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

/// Query-chunked sliding-window vision mask context (issue #4472).
///
/// When a vision prefill is longer than [`DENSE_PREFILL_MASK_MAX_TOKENS`], the
/// dense `[l, l]` f32 sliding mask with the block-wise bidirectional overlay
/// would be retained for the whole forward (4 GiB at 32k tokens). Instead the
/// forward leaves the sliding mask `None` and hands this context to each
/// sliding layer, whose `attend` builds one `[chunk, k]` mask per query chunk
/// through [`mlxcel_core::utils::sliding_window_vision_mask_chunk`].
#[derive(Clone, Copy)]
pub(crate) struct VisionSlidingMask<'a> {
    /// Per-position vision block ids (`-1` outside a vision span).
    block_ids: &'a MlxArray,
    /// Full prefill query length the `block_ids` cover.
    total_q: i32,
}

/// Overlay a blockwise bidirectional span onto an additive attention mask.
///
/// `base` is an additive f32 mask (`0.0` = attend, `-inf` = masked) of shape
/// `[q, k]` (= `[seq_len, seq_len + offset]`). `block_ids` is an int32 `[seq_len]`
/// tensor assigning each query/key position a *block id*: positions inside the
/// same contiguous image/video span share a non-negative id, and every other
/// position is `-1`. The returned mask additionally allows attention (sets the
/// additive value to `0`) wherever the query and key positions share the same
/// non-negative block id — making each vision span bidirectional in both
/// directions while leaving text↔text, text↔vision and cross-block pairs at the
/// base causal/windowed value.
///
/// This mirrors the upstream `gemma4_unified` mask construction
/// (`new_mask = base_mask | same_block`). A vision span is never split across
/// prefill chunks: the CLI and the scheduler run an embeddings prefill as one
/// unpadded pass, so `block_ids` covers every query row.
///
/// Used by: DiffusionGemma image prefill
/// (`DiffusionGemmaModel::forward_encoder_embeds`, issue #217 phase 2, all
/// layers). The Gemma 4 and Gemma 4 Unified sliding-layer prefill masks call
/// [`overlay_block_bidirectional_windowed`] directly.
pub(crate) fn overlay_block_bidirectional(
    base: &MlxArray,
    block_ids: &MlxArray,
) -> UniquePtr<MlxArray> {
    overlay_block_bidirectional_windowed(base, block_ids, None)
}

/// [`overlay_block_bidirectional`] with an optional sliding-window bound on
/// the opened pairs.
///
/// With `window = Some(w)` a same-block key that lies *behind* the query is
/// opened only while it is still inside the window (`q - k < w`); same-block
/// keys ahead of the query are opened without a bound. This is the
/// transformers sliding-layer composition `AND(sliding_window, OR(causal,
/// blockwise))` (`create_masks_for_vision_model`), so an image longer than the
/// window (the 1120-token budget against a 1024 window) never reaches past the
/// window through the overlay. `window = None` is the unbounded overlay.
///
/// The key axis is right-aligned with the query axis: query row `r` sits at
/// key column `r + (k - q)`, which holds for the fresh prefill (`k == q`), a
/// cached prefix (`k > q`) and the capped window (`k < q`).
///
/// Used by: Gemma 4 and Gemma 4 Unified sliding-layer prefill masks
/// (`Gemma4TextModel::forward_with_speculative_sinks`).
pub(crate) fn overlay_block_bidirectional_windowed(
    base: &MlxArray,
    block_ids: &MlxArray,
    window: Option<i32>,
) -> UniquePtr<MlxArray> {
    let base_shape = mlxcel_core::array_shape(base);
    debug_assert!(
        base_shape.len() >= 2,
        "base attention mask must be at least 2-D, got shape {base_shape:?}",
    );
    let q = base_shape[base_shape.len() - 2];
    let k = base_shape[base_shape.len() - 1];

    // Align the per-position block ids to the query (rows) and key (cols)
    // axes. For single-chunk prefill q == k == seq_len; two key-axis mismatches
    // are handled:
    // * `k > id_len` (cached prefix, offset > 0): the leading `k - id_len` key
    //   columns are the already-cached prefix and get id -1 (left pad) so they
    //   never participate in a same-block match.
    // * `k < id_len` (sliding-window cap): when `seq_len > sliding_window`,
    //   `create_causal_mask_with_window` caps the key axis to the last `k`
    //   logical positions (the rotating window holds only the most recent `k`
    //   keys). Column `k_c` then maps to logical key position
    //   `(id_len - k) + k_c`, so align the key-side ids to the trailing `k`
    //   block ids. Aligning to the tail keeps each span's same-block match
    //   intact for the keys the window retains without leaking attention
    //   outside the windowed key axis (issue #164). An image can be longer
    //   than the window (a 1120-token budget against a 1024 window); the
    //   window bound below closes its keys that fall behind the window.
    let ids_shape = mlxcel_core::array_shape(block_ids);
    let id_len = if ids_shape.is_empty() {
        1
    } else {
        ids_shape[0]
    };
    let q_ids = mlxcel_core::reshape(block_ids, &[q, 1]);
    let k_ids = if k == id_len {
        mlxcel_core::reshape(block_ids, &[1, k])
    } else if k < id_len {
        // Sliding-window cap: take the trailing `k` block ids (the keys the
        // rotating window retains).
        let tail = mlxcel_core::slice(block_ids, &[id_len - k], &[id_len]);
        mlxcel_core::reshape(&tail, &[1, k])
    } else {
        // Cached prefix (offset > 0): pad the key-side ids on the left with -1
        // so cached-prefix columns are non-matching. pad_width is
        // [(before, after)] per axis.
        let pad_before = (k - id_len).max(0);
        let padded = mlxcel_core::pad(block_ids, &[pad_before, 0], -1.0);
        mlxcel_core::reshape(&padded, &[1, k])
    };

    // same_block[q, k] = (q_ids >= 0) && (q_ids == k_ids).
    let zero = mlxcel_core::from_slice_i32(&[0], &[1]);
    let q_non_neg = mlxcel_core::greater_equal(&q_ids, &zero);
    let eq = mlxcel_core::equal(&q_ids, &k_ids);
    let mut same_block = mlxcel_core::logical_and(&q_non_neg, &eq);
    if let Some(w) = window {
        // Keep same-block pairs whose key lies less than `w` behind the query
        // (`q_pos - k_pos < w`, i.e. `k_pos > q_pos - w`), with the query rows
        // right-aligned on the key axis; keys ahead of the query always pass.
        // Comparing a `[q, 1]` column with a `[1, k]` row yields the `[q, k]`
        // bool directly, so no `[q, k]` int32 distance matrix is built: the
        // mask is dense on long image prompts (4 GiB of f32 at 32k tokens),
        // and every full-size transient adds to the prefill peak.
        let q_floor = mlxcel_core::reshape(&mlxcel_core::arange_i32(k - q - w, k - w, 1), &[q, 1]);
        let k_pos = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, k, 1), &[1, k]);
        let in_window = mlxcel_core::greater(&k_pos, &q_floor);
        same_block = mlxcel_core::logical_and(&same_block, &in_window);
    }

    // new_mask = where(same_block, 0.0, base). The broadcast scalar zero gives
    // the same values and dtype as a full zero mask without allocating one.
    let zero_f32 = mlxcel_core::from_slice_f32(&[0.0], &[1]);
    mlxcel_core::where_cond(&same_block, &zero_f32, base)
}

pub struct RMSNormNoScale {
    eps: f32,
}

impl RMSNormNoScale {
    pub fn new(dim: i32, eps: f32) -> Self {
        let _ = dim;
        Self { eps }
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        mlxcel_core::fast_rms_norm_no_weight(x, self.eps)
    }

    pub(crate) fn eps(&self) -> f32 {
        self.eps
    }
}

struct SwitchGeGLU {
    gate_proj: SwitchLinear,
    up_proj: SwitchLinear,
    down_proj: SwitchLinear,
}

impl SwitchGeGLU {
    fn forward(&self, x: &MlxArray, indices: &MlxArray, hidden_size: i32) -> UniquePtr<MlxArray> {
        // `MLXCEL_PROFILE_MOE_INNER=1` emits `[MOE] name=... ms=...` per
        // sub-sub-op so the `experts` band in the sub-op profiler can be
        // drilled one level further. Like the outer profilers this forces a
        // sync at every step and distorts absolute throughput; use it only
        // for relative distribution analysis.
        let profile_inner = std::env::var("MLXCEL_PROFILE_MOE_INNER").is_ok();
        let inner_tick = |name: &str, arr: &MlxArray, last: &mut std::time::Instant| {
            if !profile_inner {
                return;
            }
            mlxcel_core::eval(arr);
            let dt = last.elapsed();
            eprintln!("[MOE] name={} ms={:.4}", name, dt.as_secs_f64() * 1000.0);
            *last = std::time::Instant::now();
        };
        let mut last = std::time::Instant::now();

        let indices_shape = mlxcel_core::array_shape(indices);
        let n_tokens = indices_shape[0];
        let top_k = indices_shape[1];
        let do_sort = n_tokens * top_k >= 64;
        if profile_inner {
            // Each (token, expert) pair reads one expert matrix, so `distinct`
            // is what a per-expert grouped read could cut `pairs` to (#2784).
            let picked = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
                indices,
                mlxcel_core::dtype::FLOAT32,
            ));
            let distinct = picked
                .iter()
                .map(|&expert| expert as u32)
                .collect::<std::collections::HashSet<_>>()
                .len();
            eprintln!(
                "[MOE] name=distinct_experts tokens={n_tokens} pairs={} distinct={distinct}",
                picked.len()
            );
        }

        // `Experts::forward` always passes a flattened `[tokens, hidden]`
        // input here. Python writes this as `expand_dims((-2, -3))`, which
        // gives `[tokens, 1, 1, hidden]`; a reshape is equivalent for this
        // rank-2 internal path and avoids an extra shape primitive in the
        // decode-hot SwitchGeGLU graph.
        let x_exp = mlxcel_core::reshape(x, &[n_tokens, 1, 1, hidden_size]);
        inner_tick("expand_dims", &x_exp, &mut last);

        if do_sort {
            let (sorted_x, sorted_idx, inv_order) = gather_sort(&x_exp, indices);
            inner_tick("gather_sort", &sorted_x, &mut last);
            let up = self.up_proj.forward(&sorted_x, &sorted_idx, true);
            inner_tick("up_proj", &up, &mut last);
            let gate = self.gate_proj.forward(&sorted_x, &sorted_idx, true);
            inner_tick("gate_proj", &gate, &mut last);
            let activated = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
            inner_tick("geglu", &activated, &mut last);
            let output = self.down_proj.forward(&activated, &sorted_idx, true);
            inner_tick("down_proj", &output, &mut last);
            let unsorted = scatter_unsort(&output, &inv_order, &indices_shape);
            inner_tick("scatter_unsort", &unsorted, &mut last);
            unsorted
        } else {
            // Decode defaults to a wider compiled SwitchGeGLU window when the
            // quantized expert weights match the supported affine 4-bit shape.
            // The separate gather_qmm path remains available as an opt-out
            // diagnostic if backend scheduling regresses on a future MLX build.
            let disable_compiled_switch =
                std::env::var_os("MLXCEL_DISABLE_COMPILED_SWITCH_QGEGLU").is_some();
            let output = if !disable_compiled_switch
                && let (Some(gate_q), Some(up_q), Some(down_q)) = (
                    self.gate_proj.quantized_parts(),
                    self.up_proj.quantized_parts(),
                    self.down_proj.quantized_parts(),
                ) {
                let output = unsafe {
                    mlxcel_core::compiled_switch_qgeglu_forward(
                        &x_exp,
                        gate_q.weight,
                        gate_q.scales,
                        gate_q.biases.as_ref().unwrap() as *const _,
                        up_q.weight,
                        up_q.scales,
                        up_q.biases.as_ref().unwrap() as *const _,
                        down_q.weight,
                        down_q.scales,
                        down_q.biases.as_ref().unwrap() as *const _,
                        indices,
                        gate_q.group_size,
                        gate_q.bits,
                        gate_q.mode,
                    )
                };
                inner_tick("switch_geglu_fused", &output, &mut last);
                output
            } else {
                let up = self.up_proj.forward(&x_exp, indices, false);
                inner_tick("up_proj", &up, &mut last);
                let gate = self.gate_proj.forward(&x_exp, indices, false);
                inner_tick("gate_proj", &gate, &mut last);
                let activated = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
                inner_tick("geglu", &activated, &mut last);
                let output = self.down_proj.forward(&activated, indices, false);
                inner_tick("down_proj", &output, &mut last);
                output
            };
            let squeezed = mlxcel_core::squeeze_axis(&output, -2);
            inner_tick("squeeze", &squeezed, &mut last);
            squeezed
        }
    }

    /// Single-token decode via the fused GeGLU MoE kernel (#268). Returns the
    /// score-weighted expert sum `[hidden]`, or `None` (caller falls back to
    /// `forward` + combine) for any unsupported config: non-affine, gate/up not
    /// 4/8-bit or down not 4/6/8-bit, gate/up bits mismatch, group_size
    /// mismatch, the Regular variant, or a non-single-token `x`.
    fn forward_fused_kernel(
        &self,
        x: &MlxArray,
        indices: &MlxArray,
        scores: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let gate = self.gate_proj.quantized_parts()?;
        let up = self.up_proj.quantized_parts()?;
        let down = self.down_proj.quantized_parts()?;
        if gate.bits != 4 && gate.bits != 8 {
            return None;
        }
        if down.bits != 4 && down.bits != 8 && down.bits != 6 {
            return None;
        }
        if gate.bits != up.bits
            || gate.group_size != up.group_size
            || gate.group_size != down.group_size
        {
            return None;
        }
        if gate.mode != "affine" || up.mode != "affine" || down.mode != "affine" {
            return None;
        }
        let gw_shape = mlxcel_core::array_shape(gate.weight.as_ref().unwrap());
        if gw_shape.len() != 3 {
            return None;
        }
        let dff = gw_shape[1];
        let din = gw_shape[2] * (32 / gate.bits);
        if down.bits == 6 && dff % 16 != 0 {
            return None;
        }
        let k = *mlxcel_core::array_shape(indices).last()?;
        let x_elems: i32 = mlxcel_core::array_shape(x).iter().product();
        if x_elems != din {
            return None;
        }
        let x_flat = mlxcel_core::reshape(x, &[din]);
        let idx_flat = mlxcel_core::reshape(indices, &[k]);
        let sc_flat = mlxcel_core::reshape(scores, &[k]);
        // The launcher refuses on a backend with no kernel port (issue #1885),
        // and `None` is exactly this function's contract for "the fast path
        // does not apply", so the caller takes the graph path. Deliberately not
        // `expect`: a direct call on such a backend is legitimate.
        mlxcel_core::fused_moe_geglu_kernel(
            &x_flat,
            &idx_flat,
            gate.weight.as_ref().unwrap(),
            gate.scales.as_ref().unwrap(),
            gate.biases.as_ref().unwrap(),
            up.weight.as_ref().unwrap(),
            up.scales.as_ref().unwrap(),
            up.biases.as_ref().unwrap(),
            down.weight.as_ref().unwrap(),
            down.scales.as_ref().unwrap(),
            down.biases.as_ref().unwrap(),
            &sc_flat,
            din,
            dff,
            k,
            gate.bits,
            down.bits,
            gate.group_size,
        )
        .ok()
    }

    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: SwitchLinear::from_weights(
                weights,
                &format!("{}.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    }
}

fn scatter_unsort(x: &MlxArray, inv_order: &MlxArray, orig_shape: &[i32]) -> UniquePtr<MlxArray> {
    let unsorted = mlxcel_core::take(x, inv_order, 0);
    let x_shape = mlxcel_core::array_shape(&unsorted);
    let n_tokens = orig_shape[0];
    let top_k = orig_shape[1];
    let reshaped = mlxcel_core::reshape(&unsorted, &[n_tokens, top_k, x_shape[1], x_shape[2]]);
    mlxcel_core::squeeze_axis(&reshaped, 2)
}

pub struct MLP {
    pub(crate) gate_proj: UnifiedLinear,
    pub(crate) up_proj: UnifiedLinear,
    pub(crate) down_proj: UnifiedLinear,
    /// The W4A4 decode MLP's stacked gate/up plane and scalars,
    /// present only on compute capability 10.x without `MLXCEL_NVFP4_W4A4_MLP=0`, and only when the checkpoint carries
    /// ModelOpt input scales with gate and up sharing theirs.
    pub(crate) w4a4: Option<W4a4Mlp>,
}

/// The W4A4 MLP's gate and up NVFP4 planes stacked into one (gate rows
/// first), so one block-scaled GEMM computes both; `gate_proj` and `up_proj`
/// become views into it, so the weights are not held twice. Also the static
/// activation scales and the GEMM epilogue factors
/// `alpha = input_scale * weight_scale_2` (gate and up share one).
pub(crate) struct W4a4Mlp {
    gate_up_w: UniquePtr<MlxArray>,
    gate_up_s: UniquePtr<MlxArray>,
    input_gate_up: UniquePtr<MlxArray>,
    input_down: UniquePtr<MlxArray>,
    alpha_gate_up: UniquePtr<MlxArray>,
    alpha_down: UniquePtr<MlxArray>,
}

impl W4a4Mlp {
    fn build(
        weights: &WeightMap,
        prefixes: [&str; 3],
        gate_proj: &mut UnifiedLinear,
        up_proj: &mut UnifiedLinear,
    ) -> Option<Self> {
        if !crate::models::sanitize::nvfp4_w4a4_mlp_enabled() {
            return None;
        }
        let [gate, up, down] = prefixes;
        let scalar = |key: String| -> Option<f32> {
            let a = mlxcel_core::astype(weights.get(&key)?, mlxcel_core::dtype::FLOAT32);
            mlxcel_core::eval(&a);
            mlxcel_core::utils::array_to_vec_f32(&a).first().copied()
        };
        let in_gate = scalar(format!("{gate}.input_scale"))?;
        let in_up = scalar(format!("{up}.input_scale"))?;
        let in_down = scalar(format!("{down}.input_scale"))?;
        let gs_gate = scalar(format!("{gate}.global_scale"))?;
        let gs_up = scalar(format!("{up}.global_scale"))?;
        let gs_down = scalar(format!("{down}.global_scale"))?;
        // One GEMM epilogue factor serves gate and up only when they share it.
        if in_gate != in_up || gs_gate != gs_up {
            return None;
        }
        let (g, u) = (gate_proj.quantized_weight()?, up_proj.quantized_weight()?);
        if g.mode != "nvfp4" || u.mode != "nvfp4" || g.biases.is_some() || u.biases.is_some() {
            return None;
        }
        let (gw, uw) = (
            mlxcel_core::array_shape(&g.weight),
            mlxcel_core::array_shape(&u.weight),
        );
        let (gs, us) = (
            mlxcel_core::array_shape(&g.scales),
            mlxcel_core::array_shape(&u.scales),
        );
        if gw.len() != 2 || gw != uw || gs != us || gs.len() != 2 || gw[0] != gs[0] {
            return None;
        }
        let rows = gw[0];
        let gate_up_w = mlxcel_core::concatenate(&g.weight, &u.weight, 0);
        let gate_up_s = mlxcel_core::concatenate(&g.scales, &u.scales, 0);
        mlxcel_core::eval(&gate_up_w);
        mlxcel_core::eval(&gate_up_s);
        let view = |a: &MlxArray, lo: i32, hi: i32| {
            let v = mlxcel_core::utils::slice_axis(a, 0, lo, hi);
            mlxcel_core::eval(&v);
            v
        };
        let gate_qw = gate_proj.quantized_weight_mut()?;
        gate_qw.weight = view(&gate_up_w, 0, rows);
        gate_qw.scales = view(&gate_up_s, 0, rows);
        let up_qw = up_proj.quantized_weight_mut()?;
        up_qw.weight = view(&gate_up_w, rows, 2 * rows);
        up_qw.scales = view(&gate_up_s, rows, 2 * rows);
        // Read through a pointer by the quantization kernel and the GEMM
        // epilogue every decode step.
        let f =
            |v: f32| mlxcel_core::utils::device_resident(&mlxcel_core::from_slice_f32(&[v], &[1]));
        Some(Self {
            gate_up_w,
            gate_up_s,
            input_gate_up: f(in_gate),
            input_down: f(in_down),
            alpha_gate_up: f(in_gate * gs_gate),
            alpha_down: f(in_down * gs_down),
        })
    }
}

fn dense_mlp_shared_quant_layout(
    gate: QuantizationParams,
    gate_mode: &str,
    up: QuantizationParams,
    up_mode: &str,
    down: QuantizationParams,
    down_mode: &str,
) -> bool {
    gate == up && gate == down && gate_mode == up_mode && gate_mode == down_mode
}

/// Whether the NVFP4 fused global-scale fold is disabled via
/// `MLXCEL_DISABLE_FUSED_GLOBAL_SCALE` (issue #698). When disabled, gemma4 MLP
/// and per-layer-input-gate paths that carry a `weight_scale_2` sidecar restore
/// the op-at-a-time bypass, where `UnifiedLinear::forward` applies the scalar.
/// Read once; accepts `1`/`true`/`on`/`yes` (case-insensitive) as truthy,
/// matching the documented disable-var value convention.
pub(crate) fn fused_global_scale_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("MLXCEL_DISABLE_FUSED_GLOBAL_SCALE")
            .ok()
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                )
            })
            .unwrap_or(false)
    })
}

/// Whether the compiled per-layer-input-gate fused path
/// (`compiled_per_layer_input_gate`) can be used for a given gate/projection
/// pair. The fused C++ path now folds the native-NVFP4 `weight_scale_2`
/// sidecar (issue #698), so a sidecar-carrying pair is eligible when the fold
/// is enabled (`fused_scale_enabled`) AND the call is single-token decode
/// (`single_token`). For multi-token prefill, the C++ bridge itself falls back
/// to an uncompiled eager fold once the sidecar is present, which regresses
/// prefill throughput versus the compiled op-at-a-time activation used below,
/// so a sidecar-carrying pair must bypass the fused path for any multi-token
/// call regardless of the fold toggle (issue #698 follow-up). When the kill
/// switch disables the fold, or the call is multi-token, a sidecar-carrying
/// pair falls through to the op-at-a-time path, where `UnifiedLinear::forward`
/// applies the scalar. Pairs with no sidecar are always eligible, exactly as
/// before.
fn per_layer_input_gate_fused_path_eligible(
    gate_qw: &mlxcel_core::layers::QuantizedWeight,
    proj_qw: &mlxcel_core::layers::QuantizedWeight,
    fused_scale_enabled: bool,
    single_token: bool,
) -> bool {
    if gate_qw.global_scale.is_some() || proj_qw.global_scale.is_some() {
        fused_scale_enabled && single_token
    } else {
        true
    }
}

/// Whether the compiled scaled dense-MLP fused path
/// (`compiled_gelu_approx_mlp_forward_global_scale`) can be used for a given
/// sidecar / kill-switch / query-length / quant-layout combination. A
/// sidecar-carrying MLP is eligible when the fold is enabled and either:
///
/// - the call is single-token decode, which uses the existing shapeless
///   compiled graph from issue #698; or
/// - the call is native ModelOpt NVFP4 prefill (group_size=16/bits=4/mode=nvfp4),
///   where issue #705 added a shape-specific compiled graph so MLX keeps the
///   prefill qmm kernel while fusing the sidecar multiplies and GeGLU
///   activation.
///
/// Other multi-token sidecar layouts still bypass the fused path because the
/// bridge would otherwise fall back to an eager C++ fold; the op-at-a-time
/// path below keeps the compiled activation and remains the safer default for
/// unknown sidecar layouts. An MLP with no sidecar is unaffected by this gate;
/// `MLP::forward` takes the separate unscaled fused path for that case
/// regardless of `single_token`.
fn dense_mlp_scaled_fused_path_eligible(
    any_sidecar: bool,
    fused_scale_enabled: bool,
    single_token: bool,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> bool {
    let native_nvfp4_prefill = !single_token && group_size == 16 && bits == 4 && mode == "nvfp4";
    any_sidecar && fused_scale_enabled && (single_token || native_nvfp4_prefill)
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Dense quantized MLP with a shared gate/up/down quant layout uses the
        // fused gate/up/gelu/down C++ path. When the projections carry a native
        // NVFP4 `weight_scale_2` sidecar (issue #693/#697), the fused scaled
        // variant folds each per-projection global scale in at the
        // mathematically correct point (issue #698): the gate scale before the
        // GeGLU activation (nonlinear), the up scale on the up product, and the
        // down scale on the fused output. Each fold reproduces
        // `apply_global_scale` byte-for-byte, so the result is bit-identical to
        // the op-at-a-time bypass. `MLXCEL_DISABLE_FUSED_GLOBAL_SCALE` restores
        // that bypass below, where each `UnifiedLinear::forward` applies its own
        // scalar.
        if let (Some(gate_qw), Some(up_qw), Some(down_qw)) = (
            self.gate_proj.quantized_weight(),
            self.up_proj.quantized_weight(),
            self.down_proj.quantized_weight(),
        ) && dense_mlp_shared_quant_layout(
            QuantizationParams {
                group_size: gate_qw.group_size,
                bits: gate_qw.bits,
            },
            &gate_qw.mode,
            QuantizationParams {
                group_size: up_qw.group_size,
                bits: up_qw.bits,
            },
            &up_qw.mode,
            QuantizationParams {
                group_size: down_qw.group_size,
                bits: down_qw.bits,
            },
            &down_qw.mode,
        ) {
            let any_sidecar = gate_qw.global_scale.is_some()
                || up_qw.global_scale.is_some()
                || down_qw.global_scale.is_some();

            // The scaled fused C++ path is now used for native NVFP4 prefill
            // as well as decode. Issue #705 adds a shape-specific compiled
            // graph for the group_size=16/bits=4/nvfp4 path so prefill avoids
            // both the old C++ eager fold and the per-projection Rust/FFI
            // sidecar dispatch. Unknown multi-token sidecar layouts still
            // bypass the fused path via `dense_mlp_scaled_fused_path_eligible`
            // because their bridge fallback remains eager rather than compiled.
            let single_token = mlxcel_core::array_shape(x)[1] == 1;

            // W4A4 MLP (FP4 activations, on by default for ModelOpt NVFP4 on
            // sm_100) at every row count: decode, batched decode and prefill,
            // as vLLM and SGLang serve the checkpoint. Prefill took twice as
            // long through dequantize + bf16 GEMM (Report Step 48). A shape
            // or backend the kernels refuse falls through to W4A16.
            if let Some(w) = &self.w4a4
                && gate_qw.mode == "nvfp4"
                && let Ok(out) = mlxcel_core::nvfp4_w4a4_gelu_mlp(
                    x,
                    &w.gate_up_w,
                    &w.gate_up_s,
                    &down_qw.weight,
                    &down_qw.scales,
                    &w.input_gate_up,
                    &w.input_down,
                    &w.alpha_gate_up,
                    &w.alpha_down,
                )
            {
                return out;
            }

            if dense_mlp_scaled_fused_path_eligible(
                any_sidecar,
                !fused_global_scale_disabled(),
                single_token,
                gate_qw.group_size,
                gate_qw.bits,
                &gate_qw.mode,
            ) {
                return unsafe {
                    mlxcel_core::compiled_gelu_approx_mlp_forward_global_scale(
                        x,
                        &gate_qw.weight,
                        &gate_qw.scales,
                        &up_qw.weight,
                        &up_qw.scales,
                        &down_qw.weight,
                        &down_qw.scales,
                        gate_qw.global_scale_ptr(),
                        up_qw.global_scale_ptr(),
                        down_qw.global_scale_ptr(),
                        gate_qw.group_size,
                        gate_qw.bits,
                        &gate_qw.mode,
                    )
                };
            }

            if !any_sidecar {
                return unsafe {
                    mlxcel_core::compiled_gelu_approx_mlp_forward(
                        x,
                        &gate_qw.weight,
                        &gate_qw.scales,
                        gate_qw.biases_ptr(),
                        &up_qw.weight,
                        &up_qw.scales,
                        up_qw.biases_ptr(),
                        &down_qw.weight,
                        &down_qw.scales,
                        down_qw.biases_ptr(),
                        gate_qw.group_size,
                        gate_qw.bits,
                        &gate_qw.mode,
                    )
                };
            }
            // any_sidecar && (kill switch set OR multi-token prefill): fall
            // through to op-at-a-time, where each `UnifiedLinear::forward`
            // applies its own scalar and the compiled activation below
            // handles the GeGLU.
        }

        if let Some(out) =
            compiled_gelu_mlp_fp16(x, &self.gate_proj, &self.up_proj, &self.down_proj)
        {
            return out;
        }

        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let hidden = mlxcel_core::compiled_geglu_approx_activation(&gate, &up);
        self.down_proj.forward(&hidden)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        layer_idx: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        config.mlp_intermediate_size(layer_idx)?;
        let gate_prefix = format!("{}.gate_proj", prefix);
        let up_prefix = format!("{}.up_proj", prefix);
        let down_prefix = format!("{}.down_proj", prefix);
        let gate_quant = config.quant_params_for(&gate_prefix);
        let up_quant = config.quant_params_for(&up_prefix);
        let down_quant = config.quant_params_for(&down_prefix);
        let mut gate_proj = UnifiedLinear::from_weights(
            weights,
            &gate_prefix,
            gate_quant.group_size,
            gate_quant.bits,
        )?;
        let mut up_proj =
            UnifiedLinear::from_weights(weights, &up_prefix, up_quant.group_size, up_quant.bits)?;
        let w4a4 = W4a4Mlp::build(
            weights,
            [&gate_prefix, &up_prefix, &down_prefix],
            &mut gate_proj,
            &mut up_proj,
        );
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &down_prefix,
                down_quant.group_size,
                down_quant.bits,
            )?,
            w4a4,
        })
    }
}

pub struct Router {
    /// Precomputed `scale * hidden_size^-0.5` fed as the weight to
    /// `fast_rms_norm`, collapsing the old
    /// `rms_norm_no_weight → multiply_scalar → multiply` trio into
    /// one fused Metal kernel to match Python's
    /// `mx.fast.rms_norm(x, self.scale * self._root_size, self.eps)`.
    pub(crate) scale_with_root: UniquePtr<MlxArray>,
    pub(crate) rms_eps: f32,
    pub(crate) proj: UnifiedLinear,
    pub(crate) per_expert_scale: UniquePtr<MlxArray>,
    pub(crate) top_k_experts: i32,
}

impl Router {
    pub fn forward(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let x = mlxcel_core::fast_rms_norm(x, &self.scale_with_root, self.rms_eps);
        let expert_scores = self.proj.forward(&x);

        // Pick top-k before softmax so softmax runs over k=8 values,
        // not the full num_experts=128. Use the same negative-kth
        // argpartition shape as mlx-lm to avoid an extra negation graph.
        let top_k_indices = mlxcel_core::argpartition(&expert_scores, -self.top_k_experts, -1);
        let top_k_indices = slice_axis(&top_k_indices, -1, -self.top_k_experts, -1);

        let top_k_weights = mlxcel_core::take_along_axis(&expert_scores, &top_k_indices, -1);
        let top_k_weights = mlxcel_core::softmax(&top_k_weights, -1);
        let expert_scale = mlxcel_core::take(&self.per_expert_scale, &top_k_indices, 0);
        let top_k_weights = mlxcel_core::multiply(&top_k_weights, &expert_scale);

        (top_k_indices, top_k_weights)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let raw_scale = get_weight_copy(weights, &format!("{}.scale", prefix))?;
        let root = (config.hidden_size as f32).powf(-0.5);
        let scale_with_root = mlxcel_core::multiply_scalar(&raw_scale, root);
        mlxcel_core::eval(&scale_with_root);

        Ok(Self {
            scale_with_root,
            rms_eps: config.rms_norm_eps,
            proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.proj", prefix),
                config.group_size(),
                config.bits(),
            )?,
            per_expert_scale: get_weight_copy(weights, &format!("{}.per_expert_scale", prefix))?,
            top_k_experts: config
                .top_k_experts
                .ok_or_else(|| "Missing top_k_experts for Gemma4 MoE router".to_string())?
                as i32,
        })
    }
}

pub struct Experts {
    switch_geglu: SwitchGeGLU,
    /// The fused NVFP4 MoE primitive's per-layer activation scales, present
    /// only when it runs in this process
    /// ([`crate::models::switch_layers::fused_moe_nvfp4_backend`]) and the
    /// layer qualifies ([`FusedNvfp4Experts::from_weights`]). The weight
    /// planes are not copied: `forward` borrows them from `switch_geglu`.
    fused: Option<FusedNvfp4Experts>,
}

/// The two static activation scales the fused NVFP4 MoE primitive takes for
/// one layer, each a `[1]` f32: `in13` for the gate and up GEMM, `in2` for
/// the down GEMM.
struct FusedNvfp4Experts {
    in13: UniquePtr<MlxArray>,
    in2: UniquePtr<MlxArray>,
}

/// `MoeActivation::kMoeGeGluTanh` of the primitive: Gemma 4's experts use the
/// tanh-approximated GELU.
const FUSED_MOE_ACTIVATION_GEGLU_TANH: i32 = 0;

/// The layer's activation scales from the per-projection maxima the loader
/// stored (`stack_expert_input_scale_max`): `in13` is the larger of gate and
/// up, `in2` is down's times
/// [`mlxcel_core::FUSED_MOE_NVFP4_DOWN_SCALE_HEADROOM`], so the prompt rows
/// whose down input runs past the calibrated range do not saturate. `None`, so the layer keeps the existing path, unless
/// both are finite and positive: the quantize kernels divide by them, and a
/// checkpoint can carry 0, a negative value, NaN or Inf.
fn fused_activation_scales(gate: f32, up: f32, down: f32) -> Option<(f32, f32)> {
    let usable = |v: f32| v.is_finite() && v > 0.0;
    let down = down * mlxcel_core::FUSED_MOE_NVFP4_DOWN_SCALE_HEADROOM;
    if !usable(gate) || !usable(up) || !usable(down) {
        return None;
    }
    Some((gate.max(up), down))
}

impl FusedNvfp4Experts {
    /// Build the layer's scales when the primitive runs and every condition
    /// holds: all three stacks are NVFP4 with group size 16 and a per-expert
    /// multiplier ([`SwitchLinear::nvfp4_expert_plane`]), and the loader
    /// stored a usable `input_scale` for each ([`fused_activation_scales`]).
    fn from_weights(weights: &WeightMap, prefix: &str, switch_geglu: &SwitchGeGLU) -> Option<Self> {
        if crate::models::switch_layers::fused_moe_nvfp4_backend()
            != crate::models::switch_layers::FusedMoeNvfp4Backend::CudaSm12x
        {
            return None;
        }
        switch_geglu.gate_proj.nvfp4_expert_plane()?;
        switch_geglu.up_proj.nvfp4_expert_plane()?;
        switch_geglu.down_proj.nvfp4_expert_plane()?;
        let scale = |proj: &str| -> Option<f32> {
            let a = weights.get(&format!("{prefix}.{proj}.input_scale"))?;
            let a = mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
            mlxcel_core::eval(&a);
            let v = mlxcel_core::utils::array_to_vec_f32(&a);
            (v.len() == 1).then(|| v[0])
        };
        let (in13, in2) =
            fused_activation_scales(scale("gate_proj")?, scale("up_proj")?, scale("down_proj")?)?;
        Some(Self {
            in13: mlxcel_core::from_slice_f32(&[in13], &[1]),
            in2: mlxcel_core::from_slice_f32(&[in2], &[1]),
        })
    }
}

/// Warn once per process that the fused NVFP4 MoE primitive refused a call
/// and the experts fell back to the existing path.
fn warn_fused_moe_nvfp4_fallback(err: &dyn std::fmt::Display) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!("fused NVFP4 MoE primitive declined ({err}); using the existing expert path");
    });
}

/// Whether an MTP verify block runs the routed experts one position at a
/// time (issue #3418). On by default; `MLXCEL_GEMMA4_MOE_VERIFY_PER_POSITION=0`
/// restores the block-wide expert product, which is not byte-identical to
/// single-token decode, so the exactness probe then declines the drafter.
fn moe_verify_per_position_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_GEMMA4_MOE_VERIFY_PER_POSITION")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

impl Experts {
    /// [`Self::forward`] for a `[1, K, D]` MTP verify block: every position
    /// alone, so each takes the kernel its single-token decode step takes.
    ///
    /// `forward` picks its kernel by the token count (the fused GeGLU kernel
    /// for one token, the compiled `gather_qmm` graph below 64 routed pairs,
    /// the sorted gather from there), and the three do not agree bit for bit,
    /// which is what kept the 26B A4B checkpoint out of the exactness probe
    /// (issue #3418). A block of K tokens reads K sets of routed experts
    /// either way, so splitting it costs kernel launches, not weight reads.
    ///
    /// Used by: `DecoderLayer::ffn_branch` inside an MTP verify block.
    pub(crate) fn forward_verify_block(
        &self,
        x: &MlxArray,
        top_k_indices: &MlxArray,
        top_k_weights: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        if shape[0] != 1 || shape[1] < 2 || !moe_verify_per_position_enabled() {
            return self.forward(x, top_k_indices, top_k_weights);
        }
        let parts: Vec<_> = (0..shape[1])
            .map(|i| {
                self.forward(
                    &slice_axis(x, 1, i, i + 1),
                    &slice_axis(top_k_indices, 1, i, i + 1),
                    &slice_axis(top_k_weights, 1, i, i + 1),
                )
            })
            .collect();
        let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
        mlxcel_core::concatenate_many(&refs, 1)
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        top_k_indices: &MlxArray,
        top_k_weights: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let s = shape[1];
        let h = shape[2];
        let k = mlxcel_core::array_shape(top_k_indices)[2];

        let x_flat = mlxcel_core::reshape(x, &[b * s, h]);
        let indices_flat = mlxcel_core::reshape(top_k_indices, &[b * s, k]);

        // Fused NVFP4 MoE primitive (opt-in, compute capability 12.x), at
        // every token count. Any refusal keeps the paths below.
        if let Some(out) = self.forward_fused_nvfp4(&x_flat, &indices_flat, top_k_weights, b * s, k)
        {
            return mlxcel_core::reshape(&out, &[b, s, h]);
        }

        // Fused single-token decode GeGLU kernel (#268) on by default
        // (MLXCEL_FUSED_MOE=0 disables); otherwise SwitchGeGLU + weighted combine
        // (also the kernel's automatic fallback).
        if b * s == 1
            && crate::models::switch_layers::fused_moe_enabled()
            && let Some(out) =
                self.switch_geglu
                    .forward_fused_kernel(&x_flat, &indices_flat, top_k_weights)
        {
            return mlxcel_core::reshape(&out, &[b, s, h]);
        }

        let expert_out = self.switch_geglu.forward(&x_flat, &indices_flat, h);
        let weights = mlxcel_core::reshape(top_k_weights, &[b * s, k, 1]);
        let weighted = mlxcel_core::multiply(&expert_out, &weights);
        let reduced = mlxcel_core::sum_axis(&weighted, -2, false);
        mlxcel_core::reshape(&reduced, &[b, s, h])
    }

    /// The fused NVFP4 MoE primitive for `[T, H]` rows, or `None` for the
    /// existing path: the primitive does not run here or the layer does not
    /// qualify (`fused` is `None`), `x` is neither bf16 nor f16, or the
    /// primitive returned an error (warned once per process).
    fn forward_fused_nvfp4(
        &self,
        x_flat: &MlxArray,
        indices_flat: &MlxArray,
        top_k_weights: &MlxArray,
        rows: i32,
        k: i32,
    ) -> Option<UniquePtr<MlxArray>> {
        let fused = self.fused.as_ref()?;
        // Binding already checked the mode and build. The CUDA primitive
        // checks the current device before launch and returns an error to
        // the fallback below. Avoid a second device query on every layer.
        let x_dtype = mlxcel_core::array_dtype(x_flat);
        if x_dtype != mlxcel_core::dtype::BFLOAT16 && x_dtype != mlxcel_core::dtype::FLOAT16 {
            return None;
        }
        let gate = self.switch_geglu.gate_proj.nvfp4_expert_plane()?;
        let up = self.switch_geglu.up_proj.nvfp4_expert_plane()?;
        let down = self.switch_geglu.down_proj.nvfp4_expert_plane()?;
        let weights_flat = mlxcel_core::reshape(top_k_weights, &[rows, k]);
        match mlxcel_core::fused_moe_nvfp4(
            x_flat,
            indices_flat,
            &weights_flat,
            gate.weight,
            gate.scales,
            up.weight,
            up.scales,
            down.weight,
            down.scales,
            gate.global_scale,
            up.global_scale,
            down.global_scale,
            &fused.in13,
            &fused.in2,
            FUSED_MOE_ACTIVATION_GEGLU_TANH,
        ) {
            Ok(out) => Some(out),
            Err(err) => {
                warn_fused_moe_nvfp4_fallback(&err);
                None
            }
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let switch_prefix = format!("{}.{}", prefix, gemma4_moe::SWITCH_GLU);
        let switch_geglu =
            SwitchGeGLU::from_weights(weights, &switch_prefix, config.group_size(), config.bits())?;
        let fused = FusedNvfp4Experts::from_weights(weights, &switch_prefix, &switch_geglu);
        Ok(Self {
            switch_geglu,
            fused,
        })
    }
}

/// Whether a layer's q/k/v load as one concatenated plane. On by default on
/// CUDA when the attention planes are dense (bf16 or f16, as in the ModelOpt
/// NVFP4 checkpoints, which leave attention unquantized): one GEMM from
/// 16 decode rows was 3 to 5% faster serving on Gemma 4 31B (B200, Report
/// Step 88), and [`fused_qkv_min_rows`] keeps smaller batches on three GEMMs.
/// Elsewhere, and for quantized planes, the separate projections stay the
/// default: on Apple Silicon a concatenated projection measured slower on
/// 26B/31B decode. `MLXCEL_GEMMA4_FUSED_QKV=1` or `=0` forces either way;
/// the older `MLXCEL_GEMMA4_ENABLE_FUSED_QKV` (presence) still forces it on.
fn fused_qkv_enabled(weights: &WeightMap, prefix: &str) -> bool {
    if let Ok(v) = std::env::var("MLXCEL_GEMMA4_FUSED_QKV") {
        return v == "1";
    }
    if std::env::var_os("MLXCEL_GEMMA4_ENABLE_FUSED_QKV").is_some() {
        return true;
    }
    mlxcel_core::cuda_arch::cuda_compute_capability().is_some()
        && weights.contains_key(&format!("{prefix}.q_proj.weight"))
        && !weights.contains_key(&format!("{prefix}.q_proj.scales"))
}

/// Rows (batch x tokens) from which a fused q/k/v plane runs as one GEMM;
/// fewer take three GEMMs on views of it ([`FusedQKVLinear::forward_rows`]).
/// `MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS` overrides the default of 16.
pub(crate) fn fused_qkv_min_rows() -> i64 {
    static MIN_ROWS: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        std::env::var("MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

enum AttentionProjection {
    Fused(FusedQKVLinear),
    Separate {
        q_proj: UnifiedLinear,
        k_proj: UnifiedLinear,
        v_proj: Option<UnifiedLinear>,
    },
    /// KV-shared layers only compute Q; K/V come from a prior non-shared layer
    /// via the `shared_kv` argument to `forward`. No k_proj, v_proj, or k_norm
    /// are constructed for these layers. Mirrors the upstream `has_kv = False`
    /// gate in Gemma4Attention.__init__ (mlx-lm PR #1158).
    KvShared {
        q_proj: UnifiedLinear,
    },
}

pub(crate) trait CacheInterface {
    fn speculative_ring_cursor(&self) -> Option<i32> {
        None
    }
    fn offset(&self) -> i32;
    fn set_offset(&mut self, offset: i32);
    fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>);
    /// Whether single-token unmasked decode should run through
    /// [`Self::attend_single_decode`] instead of gathering the full cache via
    /// [`Self::update_and_fetch`]. True for pool-backed layers (issue #3256).
    fn prefers_fused_single_decode(&self) -> bool {
        false
    }
    /// Append one token and attend directly on the pool-backed cache without
    /// materializing the full window (issue #3256).
    fn attend_single_decode(
        &mut self,
        q: &MlxArray,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        let (k, v) = self.update_and_fetch(keys, values);
        mlxcel_core::layers::attention(q, &k, &v, scale, None, 0.0, 0)
    }
}

impl CacheInterface for KVCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn set_offset(&mut self, offset: i32) {
        self.offset = offset;
    }

    fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(keys, values)
    }

    fn prefers_fused_single_decode(&self) -> bool {
        self.is_paged_backed()
    }

    fn attend_single_decode(
        &mut self,
        q: &MlxArray,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        self.attend_gathered(q, keys, values, scale, None)
    }
}

/// A window-bounded paged sliding layer (issue #3256): the ring's contract on
/// pool blocks.
impl CacheInterface for PagedSlidingKVCache {
    fn offset(&self) -> i32 {
        PagedSlidingKVCache::offset(self)
    }

    fn set_offset(&mut self, offset: i32) {
        self.kv_mut().offset = offset;
    }

    fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        PagedSlidingKVCache::update_and_fetch(self, keys, values)
    }

    fn prefers_fused_single_decode(&self) -> bool {
        true
    }

    fn attend_single_decode(
        &mut self,
        q: &MlxArray,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        PagedSlidingKVCache::attend(self, q, keys, values, scale, None)
    }
}

impl CacheInterface for RotatingKVCache {
    fn speculative_ring_cursor(&self) -> Option<i32> {
        self.speculative_ring_cursor()
    }
    fn offset(&self) -> i32 {
        self.offset
    }

    fn set_offset(&mut self, offset: i32) {
        self.offset = offset;
    }

    fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(keys, values)
    }
}

/// The `gemma4` family tag and the tensor names Gemma 4's layers are stored
/// under, as the scheduler's generic snapshot code reads them (issue #3324).
pub(crate) const GEMMA4_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "gemma4",
    label: "Gemma 4",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

/// Stack-local [`CacheInterface`] placeholder for a KV-shared layer whose
/// scheduler-owned state is [`LayerState::Empty`]. KV-shared layers only read
/// the RoPE offset from `shared_kv_store` and never write into a cache.
#[derive(Default)]
struct SharedKvCachePlaceholder {
    offset: i32,
}

impl CacheInterface for SharedKvCachePlaceholder {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn set_offset(&mut self, offset: i32) {
        self.offset = offset;
    }

    fn update_and_fetch(
        &mut self,
        _keys: UniquePtr<MlxArray>,
        _values: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        panic!("Gemma 4 KV-shared layer has no KV cache to update")
    }
}

/// The per-layer cache a Gemma 4 forward runs over: the model-owned [`Cache`]
/// (used by the pipeline stage and batched MTP target adapter) and the
/// scheduler-owned [`LayerState`] of [`Gemma4Wrapper`] (issue #3324).
pub(crate) trait Gemma4LayerCache {
    /// The single-row cache surface, or `None` for a KV-shared `Empty` slot.
    fn as_interface_opt(&mut self) -> Option<&mut dyn CacheInterface>;
    /// Current token offset of this layer (0 for `Empty`).
    fn layer_offset(&self) -> i32;
    /// Record `offset` on a KV-shared layer when the backing cache tracks it
    /// (a no-op on `LayerState::Empty`).
    fn set_shared_offset(&mut self, offset: i32);
    /// Offset if this layer holds storage of `layer_type` (`"full_attention"`
    /// or `"sliding_attention"`).
    fn offset_for_type(&self, layer_type: &str) -> Option<i32>;
    /// Live-window length if this layer holds storage of `layer_type`.
    fn live_len_for_type(&self, layer_type: &str) -> Option<i32>;
    /// The sliding ring, `None` on a global, paged-sliding, or `Empty` layer.
    fn as_rotating(&self) -> Option<&RotatingKVCache>;
    /// Whole-batch attention over `caches` when the storage supports it
    /// (pool-backed `LayerState` rows take the fused paged decode kernel,
    /// issue #3256). Returns `None` to fall back to the per-row loop.
    fn attend_batch(
        _q: &MlxArray,
        _keys: &MlxArray,
        _values: &MlxArray,
        _caches: &mut [&mut Self],
        _scale: f32,
    ) -> Option<UniquePtr<MlxArray>>
    where
        Self: Sized,
    {
        None
    }
}

/// Tensor-name and error-message vocabulary Gemma 4 hands to the shared
/// serializers in [`crate::models::kv_snapshot`]. Retained for test-only
/// compatibility checks against the generic snapshot path.
#[cfg(test)]
const GEMMA4_KV_SNAPSHOT_NAMES: KvSnapshotNames =
    KvSnapshotNames::new("Gemma 4", "standard", "rotating");

pub enum Cache {
    Standard(KVCache),
    Rotating(RotatingKVCache),
}

impl Gemma4LayerCache for Cache {
    fn as_interface_opt(&mut self) -> Option<&mut dyn CacheInterface> {
        Some(self.as_interface())
    }

    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn set_shared_offset(&mut self, offset: i32) {
        self.as_interface().set_offset(offset);
    }

    fn offset_for_type(&self, layer_type: &str) -> Option<i32> {
        match (layer_type, self) {
            ("full_attention", Self::Standard(c)) => Some(c.offset),
            ("sliding_attention", Self::Rotating(c)) => Some(c.offset),
            _ => None,
        }
    }

    fn live_len_for_type(&self, layer_type: &str) -> Option<i32> {
        match (layer_type, self) {
            ("full_attention", Self::Standard(c)) => Some(c.live_len()),
            ("sliding_attention", Self::Rotating(c)) => Some(c.visible_len()),
            _ => None,
        }
    }

    fn as_rotating(&self) -> Option<&RotatingKVCache> {
        match self {
            Self::Rotating(c) => Some(c),
            Self::Standard(_) => None,
        }
    }
}

impl Gemma4LayerCache for LayerState {
    fn as_interface_opt(&mut self) -> Option<&mut dyn CacheInterface> {
        match self {
            LayerState::Kv(c) => Some(c),
            LayerState::Rotating(c) => Some(c),
            LayerState::PagedSliding(c) => Some(c),
            LayerState::Empty => None,
            other => panic!(
                "Gemma 4 forward over a {} layer: the layer state does not match layer_state_kinds()",
                other.storage_name()
            ),
        }
    }

    fn layer_offset(&self) -> i32 {
        self.offset()
    }

    fn set_shared_offset(&mut self, _offset: i32) {
        // KV-shared layers carry `LayerState::Empty` and hold no offset state.
    }

    fn offset_for_type(&self, layer_type: &str) -> Option<i32> {
        match (layer_type, self) {
            ("full_attention", LayerState::Kv(c)) => Some(c.offset),
            ("sliding_attention", LayerState::Rotating(c)) => Some(c.offset),
            ("sliding_attention", LayerState::PagedSliding(c)) => Some(c.offset()),
            _ => None,
        }
    }

    fn live_len_for_type(&self, layer_type: &str) -> Option<i32> {
        match (layer_type, self) {
            ("full_attention", LayerState::Kv(c)) => Some(c.live_len()),
            ("sliding_attention", LayerState::Rotating(c)) => Some(c.visible_len()),
            ("sliding_attention", LayerState::PagedSliding(c)) => Some(c.live_len()),
            _ => None,
        }
    }

    fn as_rotating(&self) -> Option<&RotatingKVCache> {
        LayerState::as_rotating(self)
    }

    fn attend_batch(
        q: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        caches: &mut [&mut Self],
        scale: f32,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(LayerState::attend_batched(q, keys, values, caches, scale))
    }
}

impl Cache {
    pub(crate) fn offset(&self) -> i32 {
        match self {
            Self::Standard(cache) => cache.offset,
            Self::Rotating(cache) => cache.offset,
        }
    }

    pub(crate) fn as_interface(&mut self) -> &mut dyn CacheInterface {
        match self {
            Self::Standard(cache) => cache,
            Self::Rotating(cache) => cache,
        }
    }

    /// Whether this cache holds any K/V at all.
    ///
    /// KV-shared layers (`AttentionProjections::KvShared`) never populate
    /// their own cache: they compute only Q and borrow K/V from an earlier
    /// layer. `snapshot_into` skips such a layer entirely and `restore_from`
    /// leaves it fresh, so any per-layer operation that follows a restore has
    /// to tolerate an empty cache rather than assume a populated one.
    ///
    /// A full-attention layer is asked about every buffer, not about `keys`
    /// alone: under symmetric `Turbo4` it holds K packed and has no `keys`,
    /// and reading that as "empty" would skip the truncation of a populated
    /// layer and leave it covering the whole snapshot (issue #3250). A ring
    /// keeps `keys` in both layouts it can hold.
    ///
    /// Used by: Gemma 4 [`Self::truncate_to`].
    #[cfg(test)]
    pub(crate) fn is_populated(&self) -> bool {
        match self {
            Self::Standard(cache) => !cache.snapshot_parts().holds_no_rows(),
            Self::Rotating(cache) => cache.keys.is_some(),
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Self::Standard(cache) => {
                kv_snapshot::snapshot_standard(cache, snapshot, prefix, GEMMA4_KV_SNAPSHOT_NAMES)
            }
            Self::Rotating(cache) => {
                kv_snapshot::snapshot_rotating(cache, snapshot, prefix, GEMMA4_KV_SNAPSHOT_NAMES)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn restore_from(
        &mut self,
        snapshot: &ModelStateSnapshot,
        prefix: &str,
    ) -> Result<(), String> {
        match self {
            Self::Standard(cache) => {
                kv_snapshot::restore_standard(cache, snapshot, prefix, GEMMA4_KV_SNAPSHOT_NAMES)
            }
            Self::Rotating(cache) => {
                kv_snapshot::restore_rotating(cache, snapshot, prefix, GEMMA4_KV_SNAPSHOT_NAMES)
            }
        }
    }

    /// Whether the layer state stored under `prefix` can be restored covering
    /// only its first `target_len` tokens (issue #1145).
    #[cfg(test)]
    pub(crate) fn snapshot_truncatable_to(
        snapshot: &ModelStateSnapshot,
        prefix: &str,
        target_len: i32,
    ) -> bool {
        kv_snapshot::rotating_truncatable_to(snapshot, prefix, target_len, GEMMA4_KV_SNAPSHOT_NAMES)
            && kv_snapshot::standard_truncatable_to(
                snapshot,
                prefix,
                target_len,
                GEMMA4_KV_SNAPSHOT_NAMES,
            )
    }

    /// Drop everything past `target_len` tokens (test-only compatibility helper).
    #[cfg(test)]
    pub(crate) fn truncate_to(&mut self, target_len: i32) -> Result<(), String> {
        if !self.is_populated() {
            return Ok(());
        }
        match self {
            Self::Standard(cache) => {
                kv_snapshot::truncate_standard(cache, target_len, GEMMA4_KV_SNAPSHOT_NAMES)
            }
            Self::Rotating(cache) => {
                kv_snapshot::truncate_rotating(cache, target_len, GEMMA4_KV_SNAPSHOT_NAMES)
            }
        }
    }

    /// Trim the last `n` entries from this cache, dispatching to the
    /// underlying `KVCache::trim` or `RotatingKVCache::trim`. Mirrors the
    /// upstream Python `hasattr(c, "trim")` dispatch in
    /// `Gemma4 LanguageModel.rollback_speculative_cache`.
    ///
    /// Used by: Gemma 4 MTP `rollback_speculative_cache`.
    pub(crate) fn trim_speculative(&mut self, n: i32) -> i32 {
        match self {
            Self::Standard(cache) => cache.trim(n),
            Self::Rotating(cache) => cache.trim(n),
        }
    }

    /// Add upstream-style rollback slack to sliding-window target caches used
    /// by Gemma 4 MTP. The logical attention window is unchanged; only the
    /// rotating cache's temporary storage grows so verify-block append +
    /// rollback cannot overwrite still-visible window entries.
    ///
    /// Used by: Gemma 4 MTP B=1/B>1 target adapters.
    pub(crate) fn enable_mtp_rotating_buffer(&mut self, buffer_size: i32) -> Result<(), String> {
        match self {
            Self::Standard(_) => Ok(()),
            Self::Rotating(cache) => cache.enable_speculative_buffer(buffer_size),
        }
    }

    /// Per-row tail-zero of the rotating cache for partial-accept rows in a
    /// batched verify pass. Mirrors the Python `hasattr(c, "_idx")` branch in
    /// `rollback_speculative_cache` (https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4
    /// /language.py lines 637-645):
    ///
    /// ```text
    /// kv_len = c._idx                       # post-trim write index
    /// n = max(valid_ends)                   # == max(accepted) + 1
    /// verify_start = kv_len - n
    /// for bi in range(accepted.shape[0]):
    ///     start = verify_start + valid_ends[bi]
    ///     if start < kv_len:
    ///         keys[bi, :, start:kv_len, :] = 0
    ///         values[bi, :, start:kv_len, :] = 0
    /// ```
    ///
    /// `valid_ends[bi]` is `accepted[bi] + 1` and `kv_len` is the current
    /// rotating-buffer write index (`buffer_write_idx`). The `block_size`
    /// parameter is retained for API parity with the Python signature; the
    /// effective span to zero is derived from `n = max(valid_ends)`, exactly
    /// as Python does. This step is a no-op for `Cache::Standard` (dense
    /// `KVCache`) because Python's hook gates per-row zeroing on `_idx`,
    /// which only `RotatingKVCache` exposes — the dense cache simply trims
    /// its monotonic offset and the next decode write overwrites the
    /// trimmed slot.
    ///
    /// Used by: Gemma 4 MTP `rollback_speculative_cache`.
    pub(crate) fn zero_partial_accept_tail(
        &mut self,
        valid_ends: &[i32],
        block_size: i32,
    ) -> Result<(), String> {
        let cache = match self {
            Self::Standard(_) => return Ok(()),
            Self::Rotating(cache) => cache,
        };
        if cache.keys.is_none() || cache.values.is_none() {
            return Ok(());
        }
        if valid_ends.is_empty() {
            return Ok(());
        }
        let kv_len = cache.buffer_write_idx();
        // n = max(valid_ends) — bit-identical to Python's `n = max_a + 1`
        // where `max_a = accepted.max()` and `valid_ends = accepted + 1`.
        let n = *valid_ends.iter().max().unwrap();
        if n <= 0 {
            // All rows rejected everything; nothing to zero (matches Python's
            // `max_a > 0` guard).
            return Ok(());
        }
        let verify_start = kv_len - n;
        if verify_start < 0 {
            return Err(format!(
                "zero_partial_accept_tail: n ({n}) exceeds rotating-cache write index \
                 ({kv_len}); refusing to zero a range that predates the verify pass \
                 (block_size = {block_size})"
            ));
        }
        let keys = cache.keys.as_ref().unwrap();
        let values = cache.values.as_ref().unwrap();
        let k_shape = mlxcel_core::array_shape(keys);
        let v_shape = mlxcel_core::array_shape(values);
        let batch = k_shape[0];
        if batch != valid_ends.len() as i32 {
            return Err(format!(
                "zero_partial_accept_tail: rotating-cache batch ({batch}) does not match \
                 accepted-row count ({})",
                valid_ends.len()
            ));
        }

        let k_dtype = mlxcel_core::array_dtype(keys);
        let v_dtype = mlxcel_core::array_dtype(values);
        // Walk rows individually so we can skip the no-op row (start == kv_len)
        // and apply slice_update only where the row needs it.
        let mut new_keys = mlxcel_core::copy(keys);
        let mut new_values = mlxcel_core::copy(values);
        for (bi, ve) in valid_ends.iter().copied().enumerate() {
            let start = verify_start + ve;
            if start >= kv_len {
                continue;
            }
            let span = kv_len - start;
            let bi_i = bi as i32;
            let k_zero = mlxcel_core::zeros(&[1, k_shape[1], span, k_shape[3]], k_dtype);
            let v_zero = mlxcel_core::zeros(&[1, v_shape[1], span, v_shape[3]], v_dtype);
            new_keys = mlxcel_core::slice_update(
                &new_keys,
                &k_zero,
                &[bi_i, 0, start, 0],
                &[bi_i + 1, k_shape[1], kv_len, k_shape[3]],
            );
            new_values = mlxcel_core::slice_update(
                &new_values,
                &v_zero,
                &[bi_i, 0, start, 0],
                &[bi_i + 1, v_shape[1], kv_len, v_shape[3]],
            );
        }
        cache.keys = Some(new_keys);
        cache.values = Some(new_values);
        Ok(())
    }

    /// Issue #203: close each row's post-rollback position hole by moving the
    /// row's accepted verify-window K/V down to the row's logical valid end,
    /// so every row's cache content stays a contiguous prefix (physical slot
    /// == logical position), exactly like its standalone B = 1 run.
    ///
    /// Coordinates: `ve_pre[r]` is row `r`'s logical valid end BEFORE this
    /// round's verify window (`left_padding[r] + kv_valid_len[r]`); the
    /// window of `width` tokens was appended at the shared physical offset
    /// `o_pre = self.offset() - width`. Row `r` accepted `accepted[r] + 1`
    /// window tokens (bonus + accepted drafts); they move from
    /// `[o_pre, o_pre + accepted[r] + 1)` to `[ve_pre[r], ...)` (a no-op for
    /// rows already at the shared offset) and the vacated region up to
    /// `o_post = max(ve_pre[r] + accepted[r] + 1)` is zeroed. The caller
    /// trims the cache offset down to `o_post` afterwards.
    ///
    /// Both cache kinds are only ever Fp16 on this path
    /// (`make_speculative_caches` constructs plain `KVCache::new` /
    /// `RotatingKVCache::new`), so no quantization sidecars need moving.
    /// Refuses front-compacted caches (buffer slot != logical position),
    /// the eligible batched MTP regime never compacts.
    pub(crate) fn compact_partial_accept_rows(
        &mut self,
        ve_pre: &[i32],
        accepted: &[i32],
        width: i32,
    ) -> Result<(), String> {
        if ve_pre.len() != accepted.len() {
            return Err(format!(
                "compact_partial_accept_rows: ve_pre rows ({}) != accepted rows ({})",
                ve_pre.len(),
                accepted.len()
            ));
        }
        if ve_pre.is_empty() {
            return Ok(());
        }
        let offset = self.offset();
        let o_pre = offset - width;
        if o_pre < 0 {
            return Err(format!(
                "compact_partial_accept_rows: width ({width}) exceeds cache offset ({offset})"
            ));
        }
        // Validate every row BEFORE computing the global o_post or touching
        // any buffer: a single malformed row must not let an earlier row's
        // zeroing slice_update run against an inflated o_post.
        for (r, (&ve, &a)) in ve_pre.iter().zip(accepted).enumerate() {
            if ve > o_pre || a < 0 || a > width - 1 {
                return Err(format!(
                    "compact_partial_accept_rows: row {r} out of bounds \
                     (ve_pre {ve}, accepted {a}, o_pre {o_pre}, width {width})"
                ));
            }
        }
        let o_post = ve_pre
            .iter()
            .zip(accepted)
            .map(|(&v, &a)| v + a + 1)
            .max()
            .unwrap();
        // Buffer slot of logical position p is `p - slot_base`; the batched
        // MTP regime never front-compacts either cache kind, so require a
        // zero base rather than silently corrupting slots.
        let slot_base = match self {
            Self::Standard(c) => c.offset - c.live_len(),
            Self::Rotating(c) => c.offset - c.buffer_write_idx(),
        };
        if slot_base != 0 {
            return Err(format!(
                "compact_partial_accept_rows: cache buffer is front-compacted \
                 (slot base {slot_base}); the divergent batched MTP path requires \
                 the uncompacted regime"
            ));
        }
        let (keys_slot, values_slot) = match self {
            Self::Standard(c) => (&mut c.keys, &mut c.values),
            Self::Rotating(c) => (&mut c.keys, &mut c.values),
        };
        let (Some(keys), Some(values)) = (keys_slot.as_ref(), values_slot.as_ref()) else {
            return Ok(());
        };
        let k_shape = mlxcel_core::array_shape(keys);
        let v_shape = mlxcel_core::array_shape(values);
        let batch = k_shape[0];
        if batch != ve_pre.len() as i32 {
            return Err(format!(
                "compact_partial_accept_rows: cache batch ({batch}) does not match \
                 row count ({})",
                ve_pre.len()
            ));
        }
        let k_dtype = mlxcel_core::array_dtype(keys);
        let v_dtype = mlxcel_core::array_dtype(values);

        let mut new_keys = mlxcel_core::copy(keys);
        let mut new_values = mlxcel_core::copy(values);
        for (r, (&ve, &a)) in ve_pre.iter().zip(accepted).enumerate() {
            let n = a + 1;
            let bi = r as i32;
            if ve < o_pre {
                // Materialize the source slice with an explicit copy BEFORE
                // the update: a bare slice is a lazy view of the same buffer,
                // and `slice_update` may donate that buffer to its output, so
                // an overlapping move (`ve + n > o_pre`) would read
                // already-overwritten rows without the copy.
                let src_k = mlxcel_core::copy(&mlxcel_core::slice(
                    &new_keys,
                    &[bi, 0, o_pre, 0],
                    &[bi + 1, k_shape[1], o_pre + n, k_shape[3]],
                ));
                new_keys = mlxcel_core::slice_update(
                    &new_keys,
                    &src_k,
                    &[bi, 0, ve, 0],
                    &[bi + 1, k_shape[1], ve + n, k_shape[3]],
                );
                let src_v = mlxcel_core::copy(&mlxcel_core::slice(
                    &new_values,
                    &[bi, 0, o_pre, 0],
                    &[bi + 1, v_shape[1], o_pre + n, v_shape[3]],
                ));
                new_values = mlxcel_core::slice_update(
                    &new_values,
                    &src_v,
                    &[bi, 0, ve, 0],
                    &[bi + 1, v_shape[1], ve + n, v_shape[3]],
                );
            }
            // Zero the vacated region between the row's new valid end and the
            // post-trim global end. Masked out next round anyway; zeroing
            // keeps the buffers hygienic for any maskless fallback.
            let z_start = ve + n;
            if z_start < o_post {
                let span = o_post - z_start;
                let k_zero = mlxcel_core::zeros(&[1, k_shape[1], span, k_shape[3]], k_dtype);
                let v_zero = mlxcel_core::zeros(&[1, v_shape[1], span, v_shape[3]], v_dtype);
                new_keys = mlxcel_core::slice_update(
                    &new_keys,
                    &k_zero,
                    &[bi, 0, z_start, 0],
                    &[bi + 1, k_shape[1], o_post, k_shape[3]],
                );
                new_values = mlxcel_core::slice_update(
                    &new_values,
                    &v_zero,
                    &[bi, 0, z_start, 0],
                    &[bi + 1, v_shape[1], o_post, v_shape[3]],
                );
            }
        }
        *keys_slot = Some(new_keys);
        *values_slot = Some(new_values);
        Ok(())
    }
}

/// Per-row context for a DIVERGENT batched MTP verify round (issue #203):
/// some row's logical valid end lags the shared physical cache offset after
/// mixed speculative accepts. Threaded from the model forward into every
/// attention layer so queries and keys rotate at per-row logical positions
/// (`ve[r]`), while the model-level [`build_divergent_verify_mask`] excludes
/// each row's leading padding and stale gap and applies the window causality
/// at the row's logical positions.
pub(crate) struct DivergentVerifyRows<'a> {
    /// Per-row logical valid end (`left_padding[r] + kv_valid_len[r]`): the
    /// RoPE offset for the row's window tokens and the end of the row's
    /// contiguous valid prefix in the shared cache.
    pub(crate) ve: &'a [i32],
    /// Per-row resident leading prompt padding (all zero for equal-length
    /// bursts).
    pub(crate) lp: Vec<i32>,
}

pub struct Attention {
    projection: AttentionProjection,
    pub(crate) o_proj: UnifiedLinear,
    pub(crate) q_norm: RMSNorm,
    /// `None` for KV-shared layers — those layers never call `project_kv` and
    /// therefore never need k_norm.  See `AttentionProjection::KvShared`.
    pub(crate) k_norm: Option<RMSNorm>,
    pub(crate) v_norm: RMSNormNoScale,
    pub(crate) n_heads: i32,
    pub(crate) n_kv_heads: i32,
    pub(crate) head_dim: i32,
    /// For `rope_type == "default"`, this is `head_dim * partial_rotary_factor`
    /// (the historical mlxcel / pre-bb91e23 mlx-vlm behavior).
    /// For `rope_type == "proportional"`, this is unused; proportional RoPE
    /// is driven by the precomputed full-head `proportional_rope_freqs` table
    /// below.
    pub(crate) rope_dims: i32,
    pub(crate) rope_theta: f32,
    /// If `Some`, the layer uses proportional RoPE (Gemma 4 full-attention
    /// layers). Holds the length-`head_dim / 2` frequency table consumed by
    /// `mlxcel_core::rope_proportional::apply_proportional_rope`; entries past
    /// the rotated prefix are `inf` so MLX's RoPE applies zero phase there.
    pub(crate) proportional_rope_freqs: Option<UniquePtr<MlxArray>>,
    /// Only meaningful when `proportional_rope_freqs.is_some()`. Matches the
    /// `partial_rotary_factor` passed in to
    /// `compute_proportional_rope_freqs`, so `apply_proportional_rope` can
    /// recompute `rotated_dims` without serializing it as a separate field.
    pub(crate) proportional_partial_rotary_factor: f32,
    pub(crate) scale: f32,
    pub(crate) is_kv_shared_layer: bool,
    pub(crate) kv_shared_layer_index: Option<usize>,
    pub(crate) store_full_length_kv: bool,
    /// The checkpoint has no KV-shared layer, so nothing reads what a donor
    /// layer stores. A decode-graph step (issue #3668) then skips the
    /// per-row donor path, whose gathered window grows with the context.
    pub(crate) stored_kv_unread: bool,
    pub(crate) use_k_eq_v: bool,
    pub(crate) window_size: i32,
    /// MTP verify issues each query row as its own maskless M=1 attention
    /// over the key prefix classic decode would see. Set from
    /// [`TextConfig::mtp_requires_linear_singleton`], the same predicate that
    /// restricts serving to B=1 linear verify on buffered caches.
    pub(crate) mtp_row_verify: bool,
    /// Row-wise verify also rotates Q and K one row at a time, so each row
    /// takes the RoPE kernel decode takes. CUDA only: there MLX's `L = 1`
    /// and `L > 1` RoPE kernels differ in the last bit (#2160).
    pub(crate) mtp_row_rope: bool,
}

impl Attention {
    /// Apply the layer's configured RoPE variant.
    ///
    /// * Proportional RoPE (Gemma 4 full-attention layers, `rope_type ==
    ///   "proportional"`): call `mx.fast.rope` across the full `head_dim`
    ///   with exponents normalized by the full dimension and an `inf`
    ///   frequency tail. This matches `mlx_lm.models.rope_utils.ProportionalRoPE`.
    /// * Default RoPE (sliding-attention layers and legacy configs): rotate
    ///   only the first `rope_dims = head_dim * partial_rotary_factor` slots
    ///   with the standard `fast_rope` kernel.
    fn apply_rope(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        if let Some(ref freqs) = self.proportional_rope_freqs {
            mlxcel_core::rope_proportional::apply_proportional_rope(
                x,
                self.head_dim,
                self.proportional_partial_rotary_factor,
                offset,
                Some(freqs),
            )
        } else {
            mlxcel_core::fast_rope(x, self.rope_dims, false, self.rope_theta, 1.0, offset)
        }
    }

    /// Rotate a `[B, H, L, D]` tensor row-by-row, applying each batch row's
    /// own RoPE offset.
    ///
    /// Used by the divergent batched MTP verify forward (issue #203): after
    /// mixed speculative accepts each row's logical position lags the shared
    /// physical cache offset, so the row's new window tokens must rotate at
    /// the row's own logical positions to keep B = 1 relative RoPE distances.
    /// B and L are tiny on that path (opt-in verify blocks), so the per-row
    /// slice/rotate/concat loop is cheap relative to the layer matmuls.
    fn apply_rope_per_row(&self, x: &MlxArray, offsets: &[i32]) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        debug_assert_eq!(shape.len(), 4, "rope input must be [B, H, L, D]");
        debug_assert_eq!(
            shape[0] as usize,
            offsets.len(),
            "apply_rope_per_row needs exactly one offset per batch row"
        );
        let mut out: Option<UniquePtr<MlxArray>> = None;
        for (r, &offset) in offsets.iter().enumerate() {
            let r_i = r as i32;
            let row =
                mlxcel_core::slice(x, &[r_i, 0, 0, 0], &[r_i + 1, shape[1], shape[2], shape[3]]);
            let rotated = self.apply_rope(&row, offset);
            out = Some(match out {
                None => rotated,
                Some(acc) => {
                    mlxcel_core::concatenate(acc.as_ref().unwrap(), rotated.as_ref().unwrap(), 0)
                }
            });
        }
        out.expect("apply_rope_per_row requires at least one batch row")
    }

    /// Per-row variant of the compiled proportional Q/K path: slice the
    /// `[B, L, n_heads_or_kv * head_dim]` projection output row by row and
    /// run each row through the SAME `compiled_q_path_proportional` fused
    /// kernel the uniform path uses, with that row's own RoPE offset.
    ///
    /// Used by the divergent batched MTP verify forward (issue #203). The
    /// offset flows into the compile window as a scalar array, so per-row
    /// offsets reuse the cached graph (one extra compile per `[1, L, ...]`
    /// shape, not per offset).
    #[allow(clippy::too_many_arguments)]
    fn compiled_q_path_proportional_per_row(
        &self,
        proj_out: &MlxArray,
        norm_weight: &MlxArray,
        norm_eps: f32,
        freqs: &MlxArray,
        n_heads: i32,
        rotated_dims: i32,
        l: i32,
        offsets: &[i32],
    ) -> UniquePtr<MlxArray> {
        let width = n_heads * self.head_dim;
        let mut out: Option<UniquePtr<MlxArray>> = None;
        for (r, &offset) in offsets.iter().enumerate() {
            let r_i = r as i32;
            let row = mlxcel_core::slice(proj_out, &[r_i, 0, 0], &[r_i + 1, l, width]);
            let rotated = mlxcel_core::compiled_q_path_proportional(
                &row,
                norm_weight,
                freqs,
                norm_eps,
                n_heads,
                self.head_dim,
                rotated_dims,
                offset,
            );
            out = Some(match out {
                None => rotated,
                Some(acc) => {
                    mlxcel_core::concatenate(acc.as_ref().unwrap(), rotated.as_ref().unwrap(), 0)
                }
            });
        }
        out.expect("compiled_q_path_proportional_per_row requires at least one batch row")
    }

    /// Rotate a `[B, H, L, D]` verify block whose positions are not
    /// consecutive.
    ///
    /// A draft tree node sits at its depth, and depth equals index only while
    /// the tree is a chain, so a flattened tree needs a position per node
    /// rather than one offset for the whole span. Without this a sibling
    /// pushes every later node one place too far along and the target
    /// verifies them somewhere they do not belong (issue #1204).
    ///
    /// Consecutive positions are rotated in one call, so a linear tree is a
    /// single `apply_rope` and stays bit-identical to the uniform path; a tree
    /// with `n` leaves costs `n + 1` calls, and `n` is in the low single
    /// digits.
    ///
    /// `positions` are **relative** to `offset`, i.e. node depths. Keeping them
    /// relative means the caller does not have to know which cache offset each
    /// layer family is at, and a linear tree's `0..L` reduces to exactly the
    /// uniform `offset` the non-tree path passes.
    fn apply_rope_per_position(
        &self,
        x: &MlxArray,
        offset: i32,
        positions: &[i32],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        debug_assert_eq!(shape.len(), 4, "rope input must be [B, H, L, D]");
        debug_assert_eq!(
            shape[2] as usize,
            positions.len(),
            "apply_rope_per_position needs exactly one position per node"
        );
        let mut out: Option<UniquePtr<MlxArray>> = None;
        let mut start = 0usize;
        while start < positions.len() {
            let mut end = start + 1;
            while end < positions.len() && positions[end] == positions[end - 1] + 1 {
                end += 1;
            }
            let run = mlxcel_core::slice(
                x,
                &[0, 0, start as i32, 0],
                &[shape[0], shape[1], end as i32, shape[3]],
            );
            let rotated = self.apply_rope(&run, offset + positions[start]);
            out = Some(match out {
                None => rotated,
                Some(acc) => {
                    mlxcel_core::concatenate(acc.as_ref().unwrap(), rotated.as_ref().unwrap(), 2)
                }
            });
            start = end;
        }
        out.expect("apply_rope_per_position requires at least one position")
    }

    /// Per-position variant of the compiled proportional Q/K path.
    ///
    /// Same run grouping as [`Self::apply_rope_per_position`] and for the same
    /// reason: a linear tree resolves to one call through the identical kernel
    /// the uniform path uses, so switching tree drafting on cannot move the
    /// numerics on the configuration it subsumes.
    #[allow(clippy::too_many_arguments)]
    fn compiled_q_path_proportional_per_position(
        &self,
        proj_out: &MlxArray,
        norm_weight: &MlxArray,
        norm_eps: f32,
        freqs: &MlxArray,
        n_heads: i32,
        rotated_dims: i32,
        offset: i32,
        positions: &[i32],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(proj_out);
        let b = shape[0];
        let width = n_heads * self.head_dim;
        let mut out: Option<UniquePtr<MlxArray>> = None;
        let mut start = 0usize;
        while start < positions.len() {
            let mut end = start + 1;
            while end < positions.len() && positions[end] == positions[end - 1] + 1 {
                end += 1;
            }
            let run = mlxcel_core::slice(proj_out, &[0, start as i32, 0], &[b, end as i32, width]);
            let rotated = mlxcel_core::compiled_q_path_proportional(
                &run,
                norm_weight,
                freqs,
                norm_eps,
                n_heads,
                self.head_dim,
                rotated_dims,
                offset + positions[start],
            );
            out = Some(match out {
                None => rotated,
                Some(acc) => {
                    mlxcel_core::concatenate(acc.as_ref().unwrap(), rotated.as_ref().unwrap(), 2)
                }
            });
            start = end;
        }
        out.expect("compiled_q_path_proportional_per_position requires at least one position")
    }

    // Used by: Gemma 4 decoder, DiffusionGemma, tensor-parallel Gemma 4.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut dyn CacheInterface,
        shared_kv: Option<(&MlxArray, &MlxArray)>,
        divergent_rows: Option<&DivergentVerifyRows<'_>>,
        tree_positions: Option<&[i32]>,
    ) -> (
        UniquePtr<MlxArray>,
        Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    ) {
        self.forward_mtp(
            x,
            mask,
            cache,
            shared_kv,
            divergent_rows,
            tree_positions,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_mtp(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut dyn CacheInterface,
        shared_kv: Option<(&MlxArray, &MlxArray)>,
        divergent_rows: Option<&DivergentVerifyRows<'_>>,
        tree_positions: Option<&[i32]>,
        mtp_verify: bool,
        vision: Option<VisionSlidingMask<'_>>,
    ) -> (
        UniquePtr<MlxArray>,
        Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];
        let offset = cache.offset();
        let ring_cursor = if mtp_verify {
            cache.speculative_ring_cursor()
        } else {
            None
        };
        let rope_offsets: Option<&[i32]> = divergent_rows.map(|ctx| ctx.ve);

        // A fused projection yields k and v with q; keep them so the k/v
        // branch below does not run the whole GEMV a second time (MLX does
        // not merge two identical matmul nodes).
        let mut fused_kv = None;
        let q_proj_out = match &self.projection {
            AttentionProjection::Fused(proj) => {
                let (q, k, v) = proj.forward_rows(x, fused_qkv_min_rows());
                fused_kv = Some((k, v));
                q
            }
            AttentionProjection::Separate { q_proj, .. }
            | AttentionProjection::KvShared { q_proj } => q_proj.forward(x),
        };

        // Fast path: full-attention Gemma 4 layers run
        // `reshape -> q_norm -> transpose -> full-head ProportionalRoPE`
        // inside a single `mx::core::compile` window. Sliding layers and
        // layers with non-proportional RoPE stay on the op-at-a-time chain.
        //
        // Divergent batched MTP verify rounds (issue #203) instead rotate
        // each row at its own logical position; `rope_offsets` is `Some` only
        // on that path. Each row goes through the SAME kernels the uniform
        // path uses (the compiled fused chain for proportional layers, the
        // op-at-a-time chain otherwise), just sliced per row, so lockstep
        // rows stay bitwise-identical to the uniform rounds and near-tie
        // argmaxes cannot flip from a kernel-path change.
        let row_rope = mtp_verify
            && self.mtp_row_rope
            && b == 1
            && l > 1
            && tree_positions.is_none()
            && rope_offsets.is_none();
        // The uniform path's head norms and rotation in two launches where
        // the kernel runs (CUDA): q in one, k and v in the other, written in
        // the `[B, H, L, D]` layout the cache and attention take.
        let fused_heads = if !row_rope && tree_positions.is_none() && rope_offsets.is_none() {
            self.fused_uniform_heads(x, &q_proj_out, fused_kv.as_ref(), b, offset)
        } else {
            None
        };
        let (fused_queries, fused_new_kv) = match fused_heads {
            Some((q, k, v)) => (Some(q), Some((k, v))),
            None => (None, None),
        };
        let queries = if let Some(queries) = fused_queries {
            queries
        } else if row_rope {
            self.head_rows_like_decode(&q_proj_out, &self.q_norm, self.n_heads, offset)
        } else if let Some(positions) = tree_positions {
            // Draft-tree verify: each node rotates at its own depth. Runs of
            // consecutive positions go through the same kernels the uniform
            // path uses, so a linear tree is one call and is bit-identical
            // to it (issue #1204).
            if let Some(ref freqs) = self.proportional_rope_freqs {
                let rotated_dims = 2 * ((self.proportional_partial_rotary_factor as f64
                    * self.head_dim as f64
                    / 2.0)
                    .floor() as i32)
                    .max(0);
                self.compiled_q_path_proportional_per_position(
                    &q_proj_out,
                    &self.q_norm.weight,
                    self.q_norm.eps,
                    freqs,
                    self.n_heads,
                    rotated_dims,
                    offset,
                    positions,
                )
            } else {
                let queries =
                    mlxcel_core::reshape(&q_proj_out, &[b, l, self.n_heads, self.head_dim]);
                let queries = self.q_norm.forward(&queries);
                let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
                self.apply_rope_per_position(&queries, offset, positions)
            }
        } else if let Some(offsets) = rope_offsets {
            if let Some(ref freqs) = self.proportional_rope_freqs {
                let rotated_dims = 2 * ((self.proportional_partial_rotary_factor as f64
                    * self.head_dim as f64
                    / 2.0)
                    .floor() as i32)
                    .max(0);
                self.compiled_q_path_proportional_per_row(
                    &q_proj_out,
                    &self.q_norm.weight,
                    self.q_norm.eps,
                    freqs,
                    self.n_heads,
                    rotated_dims,
                    l,
                    offsets,
                )
            } else {
                let queries =
                    mlxcel_core::reshape(&q_proj_out, &[b, l, self.n_heads, self.head_dim]);
                let queries = self.q_norm.forward(&queries);
                let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
                self.apply_rope_per_row(&queries, offsets)
            }
        } else if let Some(ref freqs) = self.proportional_rope_freqs {
            let rotated_dims = 2
                * ((self.proportional_partial_rotary_factor as f64 * self.head_dim as f64 / 2.0)
                    .floor() as i32)
                    .max(0);
            mlxcel_core::compiled_q_path_proportional(
                &q_proj_out,
                &self.q_norm.weight,
                freqs,
                self.q_norm.eps,
                self.n_heads,
                self.head_dim,
                rotated_dims,
                offset,
            )
        } else {
            let queries = mlxcel_core::reshape(&q_proj_out, &[b, l, self.n_heads, self.head_dim]);
            let queries = self.q_norm.forward(&queries);
            let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
            self.apply_rope(&queries, offset)
        };

        if self.is_kv_shared_layer
            && let Some((keys, values)) = shared_kv
        {
            let attn_out = self.attend(
                &queries,
                keys,
                values,
                mask,
                mtp_verify,
                ring_cursor,
                vision,
            );
            return (self.project_output(&attn_out, b, l), None);
        }

        let (new_keys, new_values) = match fused_new_kv {
            Some(kv) => kv,
            None => self.project_kv_tensors(
                x,
                fused_kv,
                b,
                l,
                offset,
                rope_offsets,
                tree_positions,
                row_rope,
            ),
        };
        if l == 1
            && mask.is_none()
            && !mtp_verify
            && !self.store_full_length_kv
            && cache.prefers_fused_single_decode()
        {
            let attn_out = cache.attend_single_decode(&queries, new_keys, new_values, self.scale);
            return (self.project_output(&attn_out, b, l), None);
        }
        let (keys, values) = cache.update_and_fetch(new_keys, new_values);
        let attn_out = self.attend(
            &queries,
            &keys,
            &values,
            mask,
            mtp_verify,
            ring_cursor,
            vision,
        );
        let stored = if self.store_full_length_kv {
            Some((keys, values))
        } else {
            None
        };

        (self.project_output(&attn_out, b, l), stored)
    }

    fn attend(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        mask: Option<&MlxArray>,
        mtp_verify: bool,
        ring_cursor: Option<i32>,
        vision: Option<VisionSlidingMask<'_>>,
    ) -> UniquePtr<MlxArray> {
        let query_len = mlxcel_core::array_shape(queries)[2];
        let local_mask = trim_mask_to_keys(mask, keys, query_len);
        // Row-wise MTP verify (31B and 12B; see
        // `TextConfig::mtp_requires_linear_singleton`). A batched M=K block
        // and classic M=1 decode select different kernels or reductions:
        // unfused full attention at head_dim 512 picks different matmul
        // reductions for M=K and M=1 (first measured at layer 41 on the 31B
        // QAT checkpoint), and on CUDA only M<4 reaches the fused
        // `sdpa_vector` kernel classic decode uses at head_dim 256 (#2160).
        // Keep projections batched, but reproduce each decode query's shape,
        // visible key prefix and maskless dispatch. An all-zero mask still
        // selects different reductions.
        if mtp_verify
            && self.mtp_row_verify
            && let Some(rows) = verify_attention::attend_verify_rows(
                queries,
                keys,
                values,
                self.scale,
                self.window_size,
                ring_cursor,
            )
        {
            return rows;
        }

        // A vision prefill past the dense-mask limit leaves the sliding mask
        // `None` and builds one `[chunk, k]` mask per query chunk instead of
        // retaining a dense `[l, l]` f32 mask for the whole forward (#4472).
        // A key axis shorter than the full query length cannot be aligned
        // column-for-column with the block ids; leave it to the maskless
        // causal path, exactly where `trim_mask_to_keys` discards the dense
        // mask in that case.
        if local_mask.is_none()
            && let Some(vision) = vision
            && mlxcel_core::array_shape(keys)[2] >= vision.total_q
        {
            return mlxcel_core::layers::vision_sliding_prefill_attention(
                queries,
                keys,
                values,
                self.scale,
                self.window_size,
                vision.block_ids,
                vision.total_q,
            );
        }

        // When mask was discarded (undersized) or originally None,
        // use causal attention if possible. A multi-token query whose keys all
        // fit inside a sliding layer's window sees a plain causal mask, so it
        // takes the maskless causal mode (window 0) instead of building a
        // windowed mask array inside `causal_attention`.
        if local_mask.is_none() {
            let key_len = mlxcel_core::array_shape(keys)[2];
            let window = if query_len > 1 && self.window_size > 0 && key_len <= self.window_size {
                0
            } else {
                self.window_size
            };
            return mlxcel_core::causal_attention(queries, keys, values, self.scale, 0.0, window);
        }

        let mask_ptr = local_mask
            .as_ref()
            .map(|m| m.as_ref().unwrap() as *const MlxArray)
            .unwrap_or(std::ptr::null());

        unsafe {
            mlxcel_core::layers::attention_from_ptr(
                queries,
                keys,
                values,
                self.scale,
                mask_ptr,
                0.0,
                self.window_size,
            )
        }
    }

    fn project_output(&self, attn_out: &MlxArray, b: i32, l: i32) -> UniquePtr<MlxArray> {
        let attn_out = mlxcel_core::transpose_axes(attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.n_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }

    /// [`mlxcel_core::layers::head_norm_rope_batched`] over the uniform path's
    /// q, k and v at `offset`: `None` on a KV-shared layer, when the kernel
    /// cannot run, or when `MLXCEL_HEAD_NORM_ROPE=0`. The k and v projections
    /// built here for a separate-projection layer are lazy and only run when
    /// the kernel does.
    fn fused_uniform_heads(
        &self,
        x: &MlxArray,
        q_proj_out: &MlxArray,
        fused_kv: Option<&(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
        b: i32,
        offset: i32,
    ) -> Option<(
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    )> {
        if self.is_kv_shared_layer {
            return None;
        }
        let k_norm = self.k_norm.as_ref()?;
        let separate;
        let (raw_keys, raw_values): (&MlxArray, &MlxArray) = match (&self.projection, fused_kv) {
            (AttentionProjection::Fused(_), Some((k, v))) => (k, v),
            (AttentionProjection::Separate { k_proj, v_proj, .. }, _) => {
                let keys = k_proj.forward(x);
                let values = if self.use_k_eq_v {
                    None
                } else {
                    Some(v_proj.as_ref()?.forward(x))
                };
                separate = (keys, values);
                (&*separate.0, separate.1.as_deref().unwrap_or(&*separate.0))
            }
            _ => return None,
        };
        let rope = match self.proportional_rope_freqs.as_deref() {
            Some(freqs) => mlxcel_core::layers::HeadRope::Freqs(freqs),
            None => mlxcel_core::layers::HeadRope::Base {
                dims: self.rope_dims,
                base: self.rope_theta,
                scale: 1.0,
            },
        };
        mlxcel_core::layers::head_norm_rope_batched(
            q_proj_out,
            raw_keys,
            raw_values,
            &self.q_norm,
            k_norm,
            Some(self.v_norm.eps()),
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            rope,
            &vec![offset; b.max(0) as usize],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_kv_tensors(
        &self,
        x: &MlxArray,
        fused_kv: Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
        b: i32,
        l: i32,
        offset: i32,
        rope_offsets: Option<&[i32]>,
        tree_positions: Option<&[i32]>,
        row_rope: bool,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let (raw_keys, raw_values) = match &self.projection {
            AttentionProjection::Fused(proj) => {
                let (k, v) = fused_kv.unwrap_or_else(|| {
                    let (_, k, v) = proj.forward_rows(x, fused_qkv_min_rows());
                    (k, v)
                });
                (k, Some(v))
            }
            AttentionProjection::Separate { k_proj, v_proj, .. } => {
                let raw_keys = k_proj.forward(x);
                let raw_values = if self.use_k_eq_v {
                    None
                } else {
                    Some(
                        v_proj
                            .as_ref()
                            .expect("Gemma4 attention expected v_proj for non-k_eq_v layer")
                            .forward(x),
                    )
                };
                (raw_keys, raw_values)
            }
            AttentionProjection::KvShared { .. } => {
                unreachable!(
                    "project_kv must not be called on a KV-shared layer; \
                     forward() should have taken the early-return shared_kv path"
                )
            }
        };

        // Fast path: on full-attention layers the K branch is the same
        // `reshape -> norm -> transpose -> full-head ProportionalRoPE` shape
        // as the Q branch, so it reuses `compiled_q_path_proportional` with
        // `n_kv_heads` and the k_norm weight.
        let k_norm = self
            .k_norm
            .as_ref()
            .expect("k_norm must be Some for non-KV-shared layers");
        let keys = if row_rope {
            self.head_rows_like_decode(&raw_keys, k_norm, self.n_kv_heads, offset)
        } else if let Some(positions) = tree_positions {
            if let Some(ref freqs) = self.proportional_rope_freqs {
                let rotated_dims = 2 * ((self.proportional_partial_rotary_factor as f64
                    * self.head_dim as f64
                    / 2.0)
                    .floor() as i32)
                    .max(0);
                self.compiled_q_path_proportional_per_position(
                    &raw_keys,
                    &k_norm.weight,
                    k_norm.eps,
                    freqs,
                    self.n_kv_heads,
                    rotated_dims,
                    offset,
                    positions,
                )
            } else {
                let keys = mlxcel_core::reshape(&raw_keys, &[b, l, self.n_kv_heads, self.head_dim]);
                let keys = k_norm.forward(&keys);
                let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
                self.apply_rope_per_position(&keys, offset, positions)
            }
        } else if let Some(offsets) = rope_offsets {
            // Divergent batched MTP verify (issue #203): rotate each row's
            // new keys at the row's own logical positions, mirroring the
            // per-row query rotation in `forward`, through the same kernels
            // the uniform path uses, sliced per row.
            if let Some(ref freqs) = self.proportional_rope_freqs {
                let rotated_dims = 2 * ((self.proportional_partial_rotary_factor as f64
                    * self.head_dim as f64
                    / 2.0)
                    .floor() as i32)
                    .max(0);
                self.compiled_q_path_proportional_per_row(
                    &raw_keys,
                    &k_norm.weight,
                    k_norm.eps,
                    freqs,
                    self.n_kv_heads,
                    rotated_dims,
                    l,
                    offsets,
                )
            } else {
                let keys = mlxcel_core::reshape(&raw_keys, &[b, l, self.n_kv_heads, self.head_dim]);
                let keys = k_norm.forward(&keys);
                let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
                self.apply_rope_per_row(&keys, offsets)
            }
        } else if let Some(ref freqs) = self.proportional_rope_freqs {
            let rotated_dims = 2
                * ((self.proportional_partial_rotary_factor as f64 * self.head_dim as f64 / 2.0)
                    .floor() as i32)
                    .max(0);
            mlxcel_core::compiled_q_path_proportional(
                &raw_keys,
                &k_norm.weight,
                freqs,
                k_norm.eps,
                self.n_kv_heads,
                self.head_dim,
                rotated_dims,
                offset,
            )
        } else {
            let keys = mlxcel_core::reshape(&raw_keys, &[b, l, self.n_kv_heads, self.head_dim]);
            let keys = k_norm.forward(&keys);
            let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
            self.apply_rope(&keys, offset)
        };

        let raw_values_ref = raw_values
            .as_ref()
            .map(|values| values.as_ref().unwrap())
            .unwrap_or_else(|| raw_keys.as_ref().unwrap());
        let values = mlxcel_core::reshape(raw_values_ref, &[b, l, self.n_kv_heads, self.head_dim]);
        let values = self.v_norm.forward(&values);
        let values = mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]);

        (keys, values)
    }

    /// DiffusionGemma canvas (decoder-mode) attention (issue #217, additive
    /// seam). Mirrors `diffusion_gemma.language.Attention.__call__` with
    /// `decoder=True`, line by line:
    ///
    /// * Q/K are projected, normed, and rotated at `offset` (the encoder
    ///   length) through the SAME kernels the encoder path uses (the compiled
    ///   proportional fused chain on full-attention layers, the op-at-a-time
    ///   chain on sliding layers), so canvas numerics match the reference.
    /// * `values_raw = v_proj(x)` when the layer has a v_proj (sliding
    ///   layers), otherwise the raw K projection (`use_k_eq_v` full-attention
    ///   layers); `values = v_norm(values_raw)`.
    /// * The read-only `encoder_kv` prefix is concatenated in front of the
    ///   canvas K/V. On sliding layers the prefix is first trimmed to the
    ///   last `sliding_window - 1` positions (the upstream O(window) trim);
    ///   with the trim applied, the no-padding decoder mask is `None`
    ///   (canvas positions attend bidirectionally to everything that
    ///   remains), so SDPA runs maskless with `self.scale` (1.0).
    /// * The cache is NEVER updated; the canvas changes every denoising step.
    pub(crate) fn forward_canvas(
        &self,
        x: &MlxArray,
        encoder_kv: Option<(&MlxArray, &MlxArray)>,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // One projection call for q, k and v (MLX does not merge two
        // identical matmul nodes, so a second call would run it again).
        let mut fused_kv = None;
        let q_proj_out = match &self.projection {
            AttentionProjection::Fused(proj) => {
                let (q, k, v) = proj.forward_rows(x, fused_qkv_min_rows());
                fused_kv = Some((k, v));
                q
            }
            AttentionProjection::Separate { q_proj, .. }
            | AttentionProjection::KvShared { q_proj } => q_proj.forward(x),
        };

        let queries = if let Some(ref freqs) = self.proportional_rope_freqs {
            let rotated_dims = 2
                * ((self.proportional_partial_rotary_factor as f64 * self.head_dim as f64 / 2.0)
                    .floor() as i32)
                    .max(0);
            mlxcel_core::compiled_q_path_proportional(
                &q_proj_out,
                &self.q_norm.weight,
                freqs,
                self.q_norm.eps,
                self.n_heads,
                self.head_dim,
                rotated_dims,
                offset,
            )
        } else {
            let queries = mlxcel_core::reshape(&q_proj_out, &[b, l, self.n_heads, self.head_dim]);
            let queries = self.q_norm.forward(&queries);
            let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
            self.apply_rope(&queries, offset)
        };

        let (raw_keys, raw_values) = match &self.projection {
            AttentionProjection::Fused(_) => {
                let (k, v) = fused_kv.take().expect("the q projection kept k and v");
                (k, Some(v))
            }
            AttentionProjection::Separate { k_proj, v_proj, .. } => {
                let raw_keys = k_proj.forward(x);
                let raw_values = if self.use_k_eq_v {
                    None
                } else {
                    Some(
                        v_proj
                            .as_ref()
                            .expect("Gemma4 attention expected v_proj for non-k_eq_v layer")
                            .forward(x),
                    )
                };
                (raw_keys, raw_values)
            }
            AttentionProjection::KvShared { .. } => {
                unreachable!(
                    "forward_canvas must not be called on a KV-shared layer; \
                     DiffusionGemma forces num_kv_shared_layers == 0"
                )
            }
        };

        let k_norm = self
            .k_norm
            .as_ref()
            .expect("k_norm must be Some for non-KV-shared layers");
        let keys = if let Some(ref freqs) = self.proportional_rope_freqs {
            let rotated_dims = 2
                * ((self.proportional_partial_rotary_factor as f64 * self.head_dim as f64 / 2.0)
                    .floor() as i32)
                    .max(0);
            mlxcel_core::compiled_q_path_proportional(
                &raw_keys,
                &k_norm.weight,
                freqs,
                k_norm.eps,
                self.n_kv_heads,
                self.head_dim,
                rotated_dims,
                offset,
            )
        } else {
            let keys = mlxcel_core::reshape(&raw_keys, &[b, l, self.n_kv_heads, self.head_dim]);
            let keys = k_norm.forward(&keys);
            let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
            self.apply_rope(&keys, offset)
        };

        let raw_values_ref = raw_values
            .as_ref()
            .map(|values| values.as_ref().unwrap())
            .unwrap_or_else(|| raw_keys.as_ref().unwrap());
        let values = mlxcel_core::reshape(raw_values_ref, &[b, l, self.n_kv_heads, self.head_dim]);
        let values = self.v_norm.forward(&values);
        let values = mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]);

        let (keys, values) = if let Some((encoder_keys, encoder_values)) = encoder_kv {
            // Sliding layers: the canvas only sees the last
            // `sliding_window - 1` encoder positions, so drop the
            // out-of-window prefix before SDPA instead of scoring thousands
            // of positions the (implicit) mask would zero anyway. Safe for
            // the dense KVCache because offset == encoder_len always holds
            // (no trailing-invalid slots).
            let window_prefix = (self.window_size - 1).max(0);
            let encoder_len = mlxcel_core::array_shape(encoder_keys)[2];
            let (encoder_keys, encoder_values) =
                if self.window_size > 0 && encoder_len > window_prefix && offset >= encoder_len {
                    (
                        slice_axis(encoder_keys, 2, encoder_len - window_prefix, encoder_len),
                        slice_axis(encoder_values, 2, encoder_len - window_prefix, encoder_len),
                    )
                } else {
                    (
                        mlxcel_core::copy(encoder_keys),
                        mlxcel_core::copy(encoder_values),
                    )
                };
            (
                mlxcel_core::concatenate(&encoder_keys, &keys, 2),
                mlxcel_core::concatenate(&encoder_values, &values, 2),
            )
        } else {
            (keys, values)
        };

        // Full bidirectional attention over [trimmed encoder prefix, canvas]:
        // batch-1 with no padding means mask == None in the reference decoder
        // mask builder. `window_size` 0 keeps the dispatch on the plain
        // (non-windowed) SDPA path.
        let attn_out =
            mlxcel_core::layers::attention(&queries, &keys, &values, self.scale, None, 0.0, 0);
        self.project_output(&attn_out, b, l)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        layer_idx: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        // The layer's attention shape comes from the shared per-layer rules
        // (`mlxcel_core::gemma4_layout`), which the OpenXLA emitter reads too
        // (#4199).
        let facts = config.geometry().layer(layer_idx)?;
        let head_dim = facts.head_dim as i32;
        let n_heads = config.num_attention_heads as i32;
        let n_kv_heads = facts.kv_heads as i32;
        let rope_params = config.rope_params_for_layer(layer_idx);
        let rope_dims = mlxcel_core::gemma4_layout::default_rope_dims(
            facts.head_dim,
            rope_params.partial_rotary_factor,
        ) as i32;
        // For `rope_type == "proportional"`, precompute the proportional
        // frequency table once per layer. The exponents are normalized by the
        // full head_dim, and the non-rotated tail is filled with `inf`,
        // matching upstream `ProportionalRoPE` semantics.
        // Other rope_types fall through to the historical partial-dim
        // `fast_rope` path (no precomputed freqs).
        let proportional_rope_freqs =
            if rope_params.rope_type == mlxcel_core::gemma4_layout::ROPE_TYPE_PROPORTIONAL {
                mlxcel_core::rope_proportional::compute_proportional_rope_freqs(
                    head_dim,
                    rope_params.partial_rotary_factor,
                    rope_params.rope_theta,
                    1.0,
                )
            } else {
                None
            };
        let proportional_partial_rotary_factor = rope_params.partial_rotary_factor;
        let use_k_eq_v = facts.k_eq_v;
        let is_kv_shared_layer = facts.kv_shared;
        let kv_shared_layer_index = facts.kv_source;
        let store_full_length_kv = facts.stores_shared_kv;

        // Separate Q/K/V projections by default, as in mlx-lm, except for
        // dense planes on CUDA; see `fused_qkv_enabled`.
        //
        // KV-shared layers never compute their own K/V — they reuse the
        // full-length cache entries from an earlier non-shared layer (passed
        // in via the `shared_kv` argument to `forward`).  Constructing
        // k_proj/v_proj/k_norm for these layers wastes VRAM and mirrors what
        // upstream mlx-lm fixed in PR #1158 (commit 4f5cbd2).
        let enable_fused_qkv = fused_qkv_enabled(weights, prefix);
        let projection = if is_kv_shared_layer {
            // Only q_proj is needed; K/V come from the shared KV cache.
            AttentionProjection::KvShared {
                q_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.q_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.q_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.q_proj", prefix)).bits,
                )?,
            }
        } else if use_k_eq_v {
            AttentionProjection::Separate {
                q_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.q_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.q_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.q_proj", prefix)).bits,
                )?,
                k_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.k_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.k_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.k_proj", prefix)).bits,
                )?,
                v_proj: None,
            }
        } else if enable_fused_qkv {
            AttentionProjection::Fused(FusedQKVLinear::from_weights_separate(
                weights,
                prefix,
                config.group_size(),
                config.bits(),
                n_heads,
                n_kv_heads,
                head_dim,
            )?)
        } else {
            AttentionProjection::Separate {
                q_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.q_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.q_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.q_proj", prefix)).bits,
                )?,
                k_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.k_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.k_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.k_proj", prefix)).bits,
                )?,
                v_proj: Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.v_proj", prefix),
                    config
                        .quant_params_for(&format!("{}.v_proj", prefix))
                        .group_size,
                    config.quant_params_for(&format!("{}.v_proj", prefix)).bits,
                )?),
            }
        };

        // k_norm is not needed for KV-shared layers: those layers never call
        // project_kv() and use the shared K from an earlier layer's cache.
        let k_norm = if is_kv_shared_layer {
            None
        } else {
            Some(RMSNorm::new(
                get_weight_copy(weights, &format!("{}.k_norm.weight", prefix))?,
                config.rms_norm_eps,
            ))
        };

        Ok(Self {
            projection,
            o_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.o_proj", prefix),
                config
                    .quant_params_for(&format!("{}.o_proj", prefix))
                    .group_size,
                config.quant_params_for(&format!("{}.o_proj", prefix)).bits,
            )?,
            q_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{}.q_norm.weight", prefix))?,
                config.rms_norm_eps,
            ),
            k_norm,
            v_norm: RMSNormNoScale::new(head_dim, config.rms_norm_eps),
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dims,
            rope_theta: rope_params.rope_theta,
            proportional_rope_freqs,
            proportional_partial_rotary_factor,
            scale: 1.0,
            is_kv_shared_layer,
            kv_shared_layer_index,
            store_full_length_kv,
            stored_kv_unread: config.geometry().stored_kv_unread(),
            use_k_eq_v,
            window_size: facts.window.map_or(0, |window| window as i32),
            mtp_row_verify: config.mtp_requires_linear_singleton(),
            mtp_row_rope: config.mtp_requires_linear_singleton()
                && mlxcel_core::cuda_is_available(),
        })
    }
}

/// The mask a sliding-window family must obey when the caller supplied one.
///
/// A caller mask states which keys are structurally allowed. It cannot also
/// state the sliding-window band, because the same mask is handed to the
/// full-attention family, which must not have one. Below the window the two
/// constraints agree and this returns the caller mask unchanged. Past it they
/// stop agreeing, and a sliding layer has to satisfy both, so this returns
/// their intersection.
///
/// The MTP draft-tree mask is what exposed the gap. Its history columns are
/// all-attend by construction, and [`trim_mask_to_keys`] crops from the right
/// without adding a band, so past the window the sliding layers were attending
/// outside their window and a linear-tree verify stopped reproducing the chain
/// path it is defined to match (issue #1204).
///
/// Two properties this rests on. Additive masks intersect by `minimum`, so a
/// caller mask that already carries the band is unchanged by intersecting it
/// again, and every existing caller that builds a window-aware mask keeps its
/// exact behavior. And the intersection always keeps each query's own
/// position, which both constraints allow, so no row can go all-masked and
/// soften to NaN.
///
/// The crop width is `min(sliding_live_len, window - 1) + l`, which is the
/// same quantity the caller of this function computes as `sliding_returned`,
/// so the result's key axis matches what the rotating cache actually returns.
///
/// Used by: Gemma 4 caller-mask forward (speculative verify, batched and
/// adopted-prefix prefill).
fn sliding_mask_from_caller(
    mask: &MlxArray,
    l: i32,
    sliding_live_len: i32,
    window: i32,
) -> UniquePtr<MlxArray> {
    if window <= 0 || sliding_live_len + l <= window {
        return mlxcel_core::copy(mask);
    }
    let band = create_sliding_window_prefill_mask(l, sliding_live_len, window);
    let band_len = *mlxcel_core::array_shape(&band).last().unwrap_or(&0);
    let mask_key_len = *mlxcel_core::array_shape(mask).last().unwrap_or(&0);
    if band_len > 0 && mask_key_len >= band_len {
        let cropped = slice_axis(mask, -1, mask_key_len - band_len, mask_key_len);
        mlxcel_core::minimum(&cropped, &band)
    } else {
        band
    }
}

fn trim_mask_to_keys(
    mask: Option<&MlxArray>,
    keys: &MlxArray,
    query_len: i32,
) -> Option<UniquePtr<MlxArray>> {
    let mask = mask?;
    let mask_shape = mlxcel_core::array_shape(mask);
    let key_shape = mlxcel_core::array_shape(keys);
    let key_len = key_shape[2];
    let mask_len = *mask_shape.last().unwrap_or(&0);
    if mask_len == key_len {
        Some(mlxcel_core::copy(mask))
    } else if mask_len > key_len {
        let start = mask_len - key_len;
        Some(slice_axis(mask, -1, start, mask_len))
    } else {
        // Mask SHORTER than the keys: discard it and let the layer fall back to
        // the maskless `causal_attention` path with its own window. This covers
        // both single-token decode and multi-token chunks.
        //
        // Single-token decode (`query_len == 1`): a caller mask built with a
        // stale offset can be shorter than the keys, but the decode kernel
        // derives its own causal / sliding-window mask, so discarding is safe.
        //
        // Multi-token chunk (`query_len > 1`): the #885 corruption on the
        // chunked-prefill path is prevented upstream by the caller-mask-branch
        // rebuild in `forward_with_speculative_sinks`, which sizes both
        // attention-family masks to the keys the caches return before this
        // function is called; on that path a too-short multi-token mask never
        // reaches here. The one legitimate too-short multi-token case that does
        // reach here is the buffered MTP `RotatingKVCache` verify path
        // (`buffer_size > 0`): its `update_and_fetch` returns `sliding_live_len
        // + query_len` uncompacted keys, which exceed the window-capped
        // `create_sliding_window_prefill_mask` axis once the live length reaches
        // the window. Discarding here and falling back to `causal_attention`
        // with the layer window is the correct, pre-#885 behaviour for that
        // chronological buffered layout. Panicking here (the #891 regression)
        // crashed the server worker on that legitimate path.
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                mask_len,
                key_len,
                query_len,
                "trim_mask_to_keys: mask shorter than key length, discarding caller mask; subsequent occurrences logged at DEBUG"
            );
        } else {
            tracing::debug!(
                mask_len,
                key_len,
                query_len,
                "trim_mask_to_keys: mask shorter than key length, discarding caller mask"
            );
        }
        None
    }
}

pub struct DecoderLayer {
    pub(crate) self_attn: Attention,
    pub(crate) mlp: MLP,
    pub(crate) input_layernorm: RMSNorm,
    pub(crate) post_attention_layernorm: RMSNorm,
    pub(crate) pre_feedforward_layernorm: RMSNorm,
    pub(crate) post_feedforward_layernorm: RMSNorm,
    pub(crate) router: Option<Router>,
    pub(crate) experts: Option<Experts>,
    pub(crate) post_feedforward_layernorm_1: Option<RMSNorm>,
    pub(crate) pre_feedforward_layernorm_2: Option<RMSNorm>,
    pub(crate) post_feedforward_layernorm_2: Option<RMSNorm>,
    pub(crate) per_layer_input_gate: Option<UnifiedLinear>,
    pub(crate) per_layer_projection: Option<UnifiedLinear>,
    pub(crate) post_per_layer_input_norm: Option<RMSNorm>,
    pub(crate) layer_scalar: UniquePtr<MlxArray>,
    pub(crate) layer_type: String,
}

/// Optional sub-op timer used by `MLXCEL_PROFILE_LAYER_SUBOPS=1` inside
/// `DecoderLayer::forward`. Each `tick` evaluates the tensor (forcing a sync)
/// and prints `[SUBOP ...] layer=.. name=.. ms=..` to stderr.
struct SubopTimer {
    enabled: bool,
    layer_idx: usize,
    last: std::time::Instant,
}

impl SubopTimer {
    fn new(enabled: bool, layer_idx: usize) -> Self {
        Self {
            enabled,
            layer_idx,
            last: std::time::Instant::now(),
        }
    }

    fn tick(&mut self, name: &str, tensor: &MlxArray) {
        if !self.enabled {
            return;
        }
        mlxcel_core::eval(tensor);
        let dt = self.last.elapsed();
        eprintln!(
            "[SUBOP] layer={:02} name={} ms={:.4}",
            self.layer_idx,
            name,
            dt.as_secs_f64() * 1000.0
        );
        self.last = std::time::Instant::now();
    }
}

impl DecoderLayer {
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut dyn CacheInterface,
        per_layer_input: Option<&MlxArray>,
        shared_kv: Option<(&MlxArray, &MlxArray)>,
    ) -> (
        UniquePtr<MlxArray>,
        Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    ) {
        let (h, stored_kv, _) = self.forward_with_profile(
            x,
            mask,
            cache,
            per_layer_input,
            shared_kv,
            usize::MAX,
            false,
            None,
            None,
            false,
            false,
            None,
            None,
            None,
        );
        (h, stored_kv)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_profile(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut dyn CacheInterface,
        per_layer_input: Option<&MlxArray>,
        shared_kv: Option<(&MlxArray, &MlxArray)>,
        layer_idx: usize,
        profile_subops: bool,
        divergent_rows: Option<&DivergentVerifyRows<'_>>,
        tree_positions: Option<&[i32]>,
        mtp_verify: bool,
        capture_probe: bool,
        normed_input: Option<UniquePtr<MlxArray>>,
        next_norm: Option<&RMSNorm>,
        vision: Option<VisionSlidingMask<'_>>,
    ) -> (
        UniquePtr<MlxArray>,
        Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
        Option<UniquePtr<MlxArray>>,
    ) {
        let mut timer = SubopTimer::new(profile_subops, layer_idx);
        // Mirror mlx-lm's `residual = x` aliasing by holding a reference to
        // the prior stage's tensor instead of copying it. The earlier
        // `mlxcel_core::copy` calls produced a MLX Copy primitive and a fresh
        // UniquePtr<MlxArray> per layer; both are wasted work since the
        // residual is only *read* by the final `add`.
        // The previous layer's fused post-feed-forward kernel may already have
        // applied this layer's input norm to `x`.
        let h_attn = match normed_input {
            Some(normed) => normed,
            None => self.input_layernorm.forward(x),
        };
        timer.tick("input_layernorm", &h_attn);
        let (h_attn, stored_kv) = self.self_attn.forward_mtp(
            &h_attn,
            mask,
            cache,
            shared_kv,
            divergent_rows,
            tree_positions,
            mtp_verify,
            vision,
        );
        timer.tick("self_attn", &h_attn);
        if capture_probe {
            probe_trace::capture(layer_idx, &self.layer_type, "attention output", &h_attn);
        }
        let (h, normed) = self.finish_layer_with_next(
            x,
            &h_attn,
            per_layer_input,
            &mut timer,
            capture_probe,
            layer_idx,
            mtp_verify,
            next_norm,
        );
        (h, stored_kv, normed)
    }

    /// Everything after self-attention: post-attention norm and residual, the
    /// feed-forward branch, the optional per-layer input gate and the layer
    /// scalar. Shared by the ordinary forward and the per-batch-row verify
    /// forward (issue #2190), which calls it once per row. `verify_block`
    /// says `x` is a `[1, K, D]` MTP verify block (issue #3418).
    #[allow(clippy::too_many_arguments)]
    fn finish_layer(
        &self,
        x: &MlxArray,
        h_attn: &MlxArray,
        per_layer_input: Option<&MlxArray>,
        timer: &mut SubopTimer,
        capture_probe: bool,
        layer_idx: usize,
        verify_block: bool,
    ) -> UniquePtr<MlxArray> {
        self.finish_layer_with_next(
            x,
            h_attn,
            per_layer_input,
            timer,
            capture_probe,
            layer_idx,
            verify_block,
            None,
        )
        .0
    }

    /// [`Self::finish_layer`] that, given the next decoder layer's input norm,
    /// may also return that norm of the output, computed by the same fused
    /// kernel as the post-feed-forward norm (CUDA). `None` in the second slot
    /// means the next layer has to normalize its input itself.
    #[allow(clippy::too_many_arguments)]
    fn finish_layer_with_next(
        &self,
        x: &MlxArray,
        h_attn: &MlxArray,
        per_layer_input: Option<&MlxArray>,
        timer: &mut SubopTimer,
        capture_probe: bool,
        layer_idx: usize,
        verify_block: bool,
        next_norm: Option<&RMSNorm>,
    ) -> (UniquePtr<MlxArray>, Option<UniquePtr<MlxArray>>) {
        // A dense layer on CUDA runs the post-attention norm, the residual add
        // and the pre-feed-forward norm as one kernel, and the post-feed-forward
        // norm, add and layer scalar as another (`gemma_norm.cpp`). The
        // per-op timer and probe split is kept on the unfused path, which also
        // serves every other backend and the MoE layers.
        let fused_ok = self.router.is_none() && !timer.enabled && !capture_probe;
        let fused_pre = if fused_ok {
            mlxcel_core::layers::gemma_norm_add_norm(
                h_attn,
                x,
                &self.post_attention_layernorm,
                &self.pre_feedforward_layernorm,
            )
        } else {
            None
        };
        let (after_attn, ffn_out) = if let Some((after_attn, h_norm)) = fused_pre {
            let out = self.mlp.forward(&h_norm);
            (after_attn, out)
        } else {
            let h_attn = self.post_attention_layernorm.forward(h_attn);
            timer.tick("post_attention_layernorm", &h_attn);
            let after_attn = mlxcel_core::add(x, &h_attn);
            timer.tick("attn_residual_add", &after_attn);
            let ffn_out = self.ffn_branch(
                &after_attn,
                timer,
                capture_probe.then_some(layer_idx),
                verify_block,
            );
            (after_attn, ffn_out)
        };
        if capture_probe {
            probe_trace::capture(layer_idx, &self.layer_type, "MLP output", &ffn_out);
        }

        let has_per_layer_gate = self.per_layer_input_gate.is_some()
            && self.per_layer_projection.is_some()
            && self.post_per_layer_input_norm.is_some()
            && per_layer_input.is_some();
        if fused_ok
            && !has_per_layer_gate
            && let Some(next_norm) = next_norm
            && let Some((h, normed)) = mlxcel_core::layers::gemma_norm_add_scale_norm(
                &ffn_out,
                &after_attn,
                &self.post_feedforward_layernorm,
                &self.layer_scalar,
                next_norm,
            )
        {
            return (h, Some(normed));
        }
        if fused_ok
            && !has_per_layer_gate
            && let Some(h) = mlxcel_core::layers::gemma_norm_add_scale(
                &ffn_out,
                &after_attn,
                &self.post_feedforward_layernorm,
                &self.layer_scalar,
            )
        {
            return (h, None);
        }

        let ffn_out = self.post_feedforward_layernorm.forward(&ffn_out);
        timer.tick("post_ffn_ln", &ffn_out);
        let after_ffn = mlxcel_core::add(&after_attn, &ffn_out);
        timer.tick("ffn_residual_add", &after_ffn);

        let h = if let (Some(gate_proj), Some(proj), Some(post_norm), Some(per_layer_input)) = (
            &self.per_layer_input_gate,
            &self.per_layer_projection,
            &self.post_per_layer_input_norm,
            per_layer_input,
        ) {
            // Fast path: when both gate and proj are quantized,
            // collapse the whole chain
            //   gate_proj → gelu_approx → mul(per_layer) → proj →
            //   post_norm → add(after_ffn)
            // into a single fused C++ call. The native-NVFP4 `global_scale`
            // sidecar (issue #693) is now folded into that call (issue #698):
            // the gate scale before the GeGLU activation and the proj scale on
            // the projected output, byte-identical to `apply_global_scale`.
            // `MLXCEL_DISABLE_FUSED_GLOBAL_SCALE` disables the fold, sending a
            // sidecar-carrying pair to the op-at-a-time chain below. So does a
            // multi-token (prefill) call: the C++ bridge falls back to an
            // uncompiled eager fold once a sidecar is present, which regresses
            // prefill versus the compiled op-at-a-time activation, so
            // multi-token inputs bypass the fused path regardless of the kill
            // switch (issue #698 follow-up).
            let combined = if let (Some(gate_qw), Some(proj_qw)) =
                (gate_proj.quantized_weight(), proj.quantized_weight())
                && per_layer_input_gate_fused_path_eligible(
                    gate_qw,
                    proj_qw,
                    !fused_global_scale_disabled(),
                    mlxcel_core::array_shape(x)[1] == 1,
                ) {
                unsafe {
                    mlxcel_core::compiled_per_layer_input_gate(
                        &after_ffn,
                        per_layer_input,
                        &gate_qw.weight,
                        &gate_qw.scales,
                        gate_qw.biases_ptr(),
                        &proj_qw.weight,
                        &proj_qw.scales,
                        proj_qw.biases_ptr(),
                        &post_norm.weight,
                        gate_qw.global_scale_ptr(),
                        proj_qw.global_scale_ptr(),
                        post_norm.eps,
                        gate_qw.group_size,
                        gate_qw.bits,
                        &gate_qw.mode,
                    )
                }
            } else {
                let gate = gate_proj.forward(&after_ffn);
                let gated = mlxcel_core::compiled_geglu_approx_activation(&gate, per_layer_input);
                let gate = proj.forward(&gated);
                let gate = post_norm.forward(&gate);
                mlxcel_core::add(&after_ffn, &gate)
            };
            timer.tick("per_layer_input_gate", &combined);
            combined
        } else {
            after_ffn
        };

        let h = mlxcel_core::multiply(&h, &self.layer_scalar);
        timer.tick("layer_scalar", &h);
        if capture_probe {
            probe_trace::capture(layer_idx, &self.layer_type, "layer output", &h);
        }
        (h, None)
    }

    /// Shared feed-forward stage: dense MLP branch plus (when present) the
    /// MoE branch, combined exactly like the upstream Gemma 4 layer. Extracted
    /// from [`Self::forward_with_profile`] verbatim so the DiffusionGemma
    /// encoder/canvas forwards (issue #217) reuse the identical op sequence;
    /// the hot autoregressive path calls this with its own timer and is
    /// byte-identical to the pre-extraction code.
    fn ffn_branch(
        &self,
        after_attn: &MlxArray,
        timer: &mut SubopTimer,
        probe: Option<usize>,
        verify_block: bool,
    ) -> UniquePtr<MlxArray> {
        // `verify_block` marks a `[1, K, D]` MTP verify block, whose routed
        // experts run per position to match single-token decode. `probe` is the layer index when the exactness probe is tracing
        // (issue #3418): each MoE product is recorded so a block that parts
        // from the chain names the product, not only "MLP output".
        let trace = |op: &'static str, tensor: &MlxArray| {
            if let Some(layer_idx) = probe {
                probe_trace::capture(layer_idx, &self.layer_type, op, tensor);
            }
        };
        if let (Some(router), Some(experts)) = (&self.router, &self.experts) {
            let h1 = self.pre_feedforward_layernorm.forward(after_attn);
            timer.tick("pre_ffn_ln_shared_mlp", &h1);
            let h1 = self.mlp.forward(&h1);
            timer.tick("shared_mlp", &h1);
            trace("MoE shared MLP", &h1);
            let h1 = self
                .post_feedforward_layernorm_1
                .as_ref()
                .expect("Missing Gemma4 MoE post_feedforward_layernorm_1")
                .forward(&h1);
            timer.tick("post_shared_mlp_ln", &h1);

            let (top_k_indices, top_k_weights) = router.forward(after_attn);
            timer.tick("router", &top_k_indices);
            trace("MoE router indices", &top_k_indices);
            trace("MoE router weights", &top_k_weights);
            let h2 = self
                .pre_feedforward_layernorm_2
                .as_ref()
                .expect("Missing Gemma4 MoE pre_feedforward_layernorm_2")
                .forward(after_attn);
            timer.tick("pre_moe_ln", &h2);
            let h2 = if verify_block {
                experts.forward_verify_block(&h2, &top_k_indices, &top_k_weights)
            } else {
                experts.forward(&h2, &top_k_indices, &top_k_weights)
            };
            timer.tick("experts", &h2);
            trace("MoE experts", &h2);
            let h2 = self
                .post_feedforward_layernorm_2
                .as_ref()
                .expect("Missing Gemma4 MoE post_feedforward_layernorm_2")
                .forward(&h2);
            timer.tick("post_moe_ln", &h2);
            let combined = mlxcel_core::add(&h1, &h2);
            timer.tick("moe_shared_add", &combined);
            trace("MoE combine", &combined);
            combined
        } else {
            let h_norm = self.pre_feedforward_layernorm.forward(after_attn);
            timer.tick("pre_ffn_ln", &h_norm);
            let out = self.mlp.forward(&h_norm);
            timer.tick("mlp", &out);
            out
        }
    }

    /// DiffusionGemma encoder-mode layer forward (issue #217, additive seam).
    ///
    /// Identical to [`Self::forward`] for a layer without per-layer inputs or
    /// KV sharing, except the final output scalar is the caller-provided
    /// `layer_scalar` (the checkpoint's per-layer ENCODER scalar at
    /// `model.encoder.language_model.layers.N.layer_scalar`) instead of the
    /// layer's stored decoder `layer_scalar`. Mirrors the
    /// `layer_scalar` override parameter on the upstream
    /// `diffusion_gemma.language.DecoderLayer.__call__`.
    pub(crate) fn forward_encoder_with_scalar(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut dyn CacheInterface,
        layer_scalar: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let mut timer = SubopTimer::new(false, usize::MAX);
        let h_attn = self.input_layernorm.forward(x);
        let (h_attn, _stored_kv) = self
            .self_attn
            .forward(&h_attn, mask, cache, None, None, None);
        let h_attn = self.post_attention_layernorm.forward(&h_attn);
        let after_attn = mlxcel_core::add(x, &h_attn);

        let ffn_out = self.ffn_branch(&after_attn, &mut timer, None, false);
        let ffn_out = self.post_feedforward_layernorm.forward(&ffn_out);
        let after_ffn = mlxcel_core::add(&after_attn, &ffn_out);

        mlxcel_core::multiply(&after_ffn, layer_scalar)
    }

    /// DiffusionGemma canvas (decoder-mode) layer forward (issue #217,
    /// additive seam).
    ///
    /// The canvas hidden states attend bidirectionally within themselves and
    /// to the read-only `encoder_kv` prefix (the cache is never written);
    /// everything after attention is the standard Gemma 4 layer with the
    /// layer's stored DECODER `layer_scalar`. Mirrors the upstream
    /// `decoder=True` path of `diffusion_gemma.language.DecoderLayer`.
    pub(crate) fn forward_canvas(
        &self,
        x: &MlxArray,
        encoder_kv: Option<(&MlxArray, &MlxArray)>,
        offset: i32,
    ) -> UniquePtr<MlxArray> {
        let mut timer = SubopTimer::new(false, usize::MAX);
        let h_attn = self.input_layernorm.forward(x);
        let h_attn = self.self_attn.forward_canvas(&h_attn, encoder_kv, offset);
        let h_attn = self.post_attention_layernorm.forward(&h_attn);
        let after_attn = mlxcel_core::add(x, &h_attn);

        let ffn_out = self.ffn_branch(&after_attn, &mut timer, None, false);
        let ffn_out = self.post_feedforward_layernorm.forward(&ffn_out);
        let after_ffn = mlxcel_core::add(&after_attn, &ffn_out);

        mlxcel_core::multiply(&after_ffn, &self.layer_scalar)
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        layer_idx: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        let enable_moe = config.enable_moe_block;
        let has_per_layer_input = config.hidden_size_per_layer_input > 0;

        Ok(Self {
            self_attn: Attention::from_weights(
                weights,
                config,
                layer_idx,
                &format!("{}.self_attn", prefix),
            )?,
            mlp: MLP::from_weights(weights, config, layer_idx, &format!("{}.mlp", prefix))?,
            input_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?,
                config.rms_norm_eps,
            ),
            post_attention_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{}.post_attention_layernorm.weight", prefix),
                )?,
                config.rms_norm_eps,
            ),
            pre_feedforward_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{}.pre_feedforward_layernorm.weight", prefix),
                )?,
                config.rms_norm_eps,
            ),
            post_feedforward_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{}.post_feedforward_layernorm.weight", prefix),
                )?,
                config.rms_norm_eps,
            ),
            router: if enable_moe {
                Some(Router::from_weights(
                    weights,
                    config,
                    &format!("{}.{}", prefix, gemma4_moe::ROUTER),
                )?)
            } else {
                None
            },
            experts: if enable_moe {
                Some(Experts::from_weights(
                    weights,
                    config,
                    &format!("{}.{}", prefix, gemma4_moe::EXPERTS),
                )?)
            } else {
                None
            },
            post_feedforward_layernorm_1: if enable_moe {
                Some(RMSNorm::new(
                    get_weight_copy(
                        weights,
                        &format!(
                            "{}.{}.weight",
                            prefix,
                            gemma4_moe::POST_FEEDFORWARD_LAYERNORM_1
                        ),
                    )?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            },
            pre_feedforward_layernorm_2: if enable_moe {
                Some(RMSNorm::new(
                    get_weight_copy(
                        weights,
                        &format!(
                            "{}.{}.weight",
                            prefix,
                            gemma4_moe::PRE_FEEDFORWARD_LAYERNORM_2
                        ),
                    )?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            },
            post_feedforward_layernorm_2: if enable_moe {
                Some(RMSNorm::new(
                    get_weight_copy(
                        weights,
                        &format!(
                            "{}.{}.weight",
                            prefix,
                            gemma4_moe::POST_FEEDFORWARD_LAYERNORM_2
                        ),
                    )?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            },
            per_layer_input_gate: if has_per_layer_input {
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.per_layer_input_gate", prefix),
                    config.group_size(),
                    config.bits(),
                )?)
            } else {
                None
            },
            per_layer_projection: if has_per_layer_input {
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.per_layer_projection", prefix),
                    config.group_size(),
                    config.bits(),
                )?)
            } else {
                None
            },
            post_per_layer_input_norm: if has_per_layer_input {
                Some(RMSNorm::new(
                    get_weight_copy(
                        weights,
                        &format!("{}.post_per_layer_input_norm.weight", prefix),
                    )?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            },
            // Read by the fused post-feed-forward norm every decode step.
            layer_scalar: mlxcel_core::utils::device_resident(&*get_weight_copy(
                weights,
                &format!("{}.layer_scalar", prefix),
            )?),
            layer_type: config.layer_type(layer_idx).to_string(),
        })
    }
}

pub struct Gemma4TextModel {
    pub(crate) embed_tokens: UnifiedEmbedding,
    pub(crate) embed_tokens_per_layer: Option<UnifiedEmbedding>,
    pub(crate) per_layer_model_projection: Option<UnifiedLinear>,
    pub(crate) per_layer_projection_scale: f32,
    pub(crate) per_layer_projection_norm: Option<RMSNorm>,
    pub(crate) layers: Vec<DecoderLayer>,
    pub(crate) norm: RMSNorm,
    pub(crate) config: TextConfig,
}

/// Output sinks for the Gemma 4 MTP speculative-decoding target hooks
///
/// All fields are `Option` so callers that do not need a hook pay zero cost
/// on the hot path — the `forward_with_speculative_sinks` consumer only
/// allocates and assigns when the corresponding sink is requested.
///
/// - [`hidden_sink`](Self::hidden_sink): When `Some`, the target appends the
///   last decoder layer's hidden state **before the final RMSNorm**
///   (matching upstream HF `_can_record_outputs={"hidden_states":
///   Gemma4TextDecoderLayer}` semantics). When the caller also supplies a
///   non-empty `capture_layer_ids` list, the sink instead receives the
///   captured layer outputs in iteration order (one entry per matching
///   layer index). Shape per entry: `[B, L, hidden_size]`, preserving the
///   model's native dtype (bf16/f16).
///
/// - [`shared_kv_sink`](Self::shared_kv_sink): When `Some`, the target
///   inserts the K/V slabs of the **last** non-KV-shared full-attention
///   layer (`"full_attention"` key) and the **last** non-KV-shared
///   sliding-attention layer (`"sliding_attention"` key). These are the
///   exact slabs the Gemma 4 MTP drafter binds against — its 4-layer
///   assistant transformer reads them in lieu of a private KV cache. Shape
///   per K and V: `[B, num_kv_heads, kv_len, head_dim]` in the model's
///   native dtype.
///
/// Used by: future `Gemma4AssistantDraftModel` and
/// `MtpGenerator`.
#[derive(Default)]
pub struct Gemma4SpeculativeSinks {
    pub hidden_sink: Option<Vec<UniquePtr<MlxArray>>>,
    pub shared_kv_sink: Option<HashMap<String, (UniquePtr<MlxArray>, UniquePtr<MlxArray>)>>,
    /// Per-node RoPE positions for a draft-tree verify block, relative to the
    /// cache offset: entry `i` is node `i`'s depth.
    ///
    /// An **input**, unlike the two sinks above, and carried here because this
    /// struct is the one thing already threaded from the MTP adapter into the
    /// forward that needs it. `None` means the block's positions are the span
    /// itself, which is what every non-tree caller wants and what a linear
    /// tree resolves to anyway (issue #1204).
    pub tree_positions: Option<Vec<i32>>,
    /// Explicit verify-only numerical parity path. Prefill and classic decode
    /// leave this false, including chunked prefills with nonzero cache offsets.
    pub mtp_verify: bool,
    /// Output: set by a per-batch-row verify forward (issue #2190) when a row
    /// that lags the shared cache offset needed sliding keys the shared ring
    /// had already compacted away, so that row's result is not decode-exact.
    pub row_verify_inexact: bool,
    /// Startup exactness diagnostics only; ordinary forwards leave this false.
    #[doc(hidden)]
    pub capture_probe: bool,
}

impl Gemma4SpeculativeSinks {
    /// Sink set that captures the target's last layer hidden state (matches
    /// `return_hidden=True` in the upstream Python signature).
    #[must_use]
    pub fn with_hidden() -> Self {
        Self {
            hidden_sink: Some(Vec::new()),
            shared_kv_sink: None,
            tree_positions: None,
            mtp_verify: false,
            row_verify_inexact: false,
            capture_probe: false,
        }
    }

    /// Sink set that captures the last full-attention + last sliding-
    /// attention K/V slabs (matches `return_shared_kv=True` upstream).
    #[must_use]
    pub fn with_shared_kv() -> Self {
        Self {
            hidden_sink: None,
            shared_kv_sink: Some(HashMap::new()),
            tree_positions: None,
            mtp_verify: false,
            row_verify_inexact: false,
            capture_probe: false,
        }
    }

    /// Sink set that captures both hidden and shared K/V — the common
    /// `Gemma4AssistantDraftModel.bind` call pattern.
    #[must_use]
    pub fn with_hidden_and_shared_kv() -> Self {
        Self {
            hidden_sink: Some(Vec::new()),
            shared_kv_sink: Some(HashMap::new()),
            tree_positions: None,
            mtp_verify: false,
            row_verify_inexact: false,
            capture_probe: false,
        }
    }
}

/// Test-only record of `sinks.mtp_verify` per sink-aware forward, so a lib
/// test can assert which forwards a target adapter marks as verify forwards
/// without a checkpoint whose geometry takes the row-wise path (issue #2190).
#[cfg(test)]
pub(crate) mod mtp_verify_log {
    use std::cell::RefCell;

    thread_local! {
        static LOG: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn record(mtp_verify: bool) {
        LOG.with(|log| log.borrow_mut().push(mtp_verify));
    }

    /// Drain the flags recorded on this thread since the last call.
    pub(crate) fn take() -> Vec<bool> {
        LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
    }
}

impl Gemma4TextModel {
    /// The first sliding layer's attention, whose head counts and head dim
    /// every sliding layer shares; `None` for a model with no sliding layer.
    fn first_sliding_attention(&self) -> Option<&Attention> {
        self.layers
            .iter()
            .find(|layer| layer.layer_type != "full_attention")
            .map(|layer| &layer.self_attn)
    }

    /// Whether any decoder layer belongs to `layer_type`. A family with no
    /// layer never consumes its mask, so the #2410 trim does not need one for
    /// it.
    fn uses_layer_family(&self, layer_type: &str) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.layer_type == layer_type)
    }

    /// The single-query-row masks the KV-shared tail needs once `h` is trimmed
    /// to the sampled row (issue #2410).
    ///
    /// `geometry` is `(global offset, global live length, sliding offset,
    /// sliding live length)` sampled before the layer loop. Returns `None`
    /// when the trim cannot reproduce the full-width masks exactly, in which
    /// case the caller leaves the tail untrimmed and the forward is unchanged.
    ///
    /// A family whose plain mask exists is sliced, which is exact by
    /// construction. A family without one is fine at the last query row (a
    /// one-row causal / windowed attention over the retained keys is the
    /// decode shape the untrimmed path would reach anyway) and for an interior
    /// row only when its keys are full length, so the row can be rebuilt from
    /// its absolute position.
    fn trimmed_tail_row_masks(
        &self,
        p: i32,
        query_len: i32,
        global_mask: Option<&MlxArray>,
        sliding_mask: Option<&MlxArray>,
        geometry: (i32, i32, i32, i32),
    ) -> Option<(Option<UniquePtr<MlxArray>>, Option<UniquePtr<MlxArray>>)> {
        let (global_offset, global_live, sliding_offset, sliding_live) = geometry;
        let global = if self.uses_layer_family("full_attention") {
            trimmed_family_row_mask(
                global_mask,
                global_offset + p,
                global_live + query_len,
                global_live == global_offset,
                p,
                query_len,
            )?
        } else {
            None
        };
        let sliding = if self.uses_layer_family("sliding_attention") {
            // A `None` sliding mask means either every retained key is inside
            // the window (full-length keys, no band to apply) or that the
            // native over-window route left it out. Only the first can be
            // rebuilt for an interior row; past the window, only the last row
            // is exact.
            let within_window = sliding_live + query_len <= self.config.sliding_window as i32;
            trimmed_family_row_mask(
                sliding_mask,
                sliding_offset + p,
                sliding_live + query_len,
                within_window,
                p,
                query_len,
            )?
        } else {
            None
        };
        Some((global, sliding))
    }

    /// Whether this forward is a B > 1 MTP verify that must run per batch
    /// row (issue #2190).
    ///
    /// The row-wise geometries (`mtp_row_verify`, set from
    /// [`TextConfig::mtp_requires_linear_singleton`]) match classic decode
    /// only when every verify row goes through exactly the B = 1 calls: a
    /// `[B, K]` block puts `B * K` rows into each quantized matmul, which
    /// leaves the per-row-exact qmv window at `B * K >= 8`, and the compiled
    /// GeGLU gate counts the same rows. Linear chains only (no tree
    /// positions, no caller mask) and no resident left padding, whose padded
    /// RoPE frame cannot match a standalone row. B = 1 keeps the existing
    /// linear verify layout.
    pub(crate) fn batch_row_verify(
        &self,
        b: i32,
        mask: Option<&MlxArray>,
        sinks: Option<&Gemma4SpeculativeSinks>,
        left_padding: Option<&[i32]>,
    ) -> bool {
        b > 1
            && mask.is_none()
            && sinks.is_some_and(|s| s.mtp_verify && s.tree_positions.is_none())
            && !left_padding.is_some_and(|lp| lp.iter().any(|&p| p > 0))
            && !mtp_divergent_fix_disabled()
            && self.mtp_row_verify_enabled()
    }

    /// Whether the layers take the row-wise MTP verify path.
    pub(crate) fn mtp_row_verify_enabled(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.self_attn.mtp_row_verify)
    }

    pub(crate) fn forward<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            None,
            None,
            false,
            None,
            None,
            None,
            None,
        )
    }

    /// Forward pass with optional speculative-decoding hooks for the Gemma 4
    /// MTP target path.
    ///
    /// When `sinks` is `None`, behaves exactly like [`Self::forward`] (zero
    /// overhead beyond the wrapping struct).
    ///
    /// When `sinks` is `Some(&mut sinks)`:
    /// - If `sinks.hidden_sink` is `Some` and `capture_layer_ids` is empty
    ///   or `None`, the LAST decoder layer's pre-norm hidden state is
    ///   appended exactly once (matching upstream Python semantics:
    ///   `hidden_sink.append(h)` after the layer loop, before `self.norm`).
    /// - If `sinks.hidden_sink` is `Some` and `capture_layer_ids` is
    ///   non-empty, hidden states at the listed layer indices are appended
    ///   in the order they are produced (the layer loop's natural ascending
    ///   index order).
    /// - If `sinks.shared_kv_sink` is `Some`, the K and V slabs returned by
    ///   `Attention::forward` on the last non-KV-shared full-attention layer
    ///   and the last non-KV-shared sliding-attention layer are inserted
    ///   under the keys `"full_attention"` and `"sliding_attention"`. Each
    ///   value is the `(K, V)` tuple in `[B, num_kv_heads, kv_len, head_dim]`
    ///   shape and the model's native dtype.
    ///
    /// The hidden-state and shared-K/V captures intentionally preserve the
    /// model's native bf16/f16 dtype — no f32 promotion (per
    /// `docs/apple-silicon-precision.md`).
    ///
    /// `per_row_valid_end` (issue #163) is the per-row logical valid key end
    /// (`left_padding[r] + kv_valid_len[r]`) supplied only by the batched MTP
    /// verify forward. After divergent accepts a shorter row's valid end lags
    /// the physical cache offset; the keys in `[per_row_valid_end[r], offset)`
    /// are that row's stale rejected-draft / zeroed tail. When `Some`, those gap
    /// columns are excluded from the derived masks via [`mask_stale_key_gap`] so
    /// each row's logits match its standalone B = 1 run (whose exact cache trim
    /// has no such gap); the current window's keys `[offset, offset + l)` keep
    /// base causal semantics. `None` (every non-batched-verify caller) is a
    /// byte-identical no-op, as is a uniform round where every `ve[r] == offset`.
    ///
    /// `keep_row` (issue #2410) is the sampled row of a prefill that only needs
    /// one position's logits. When the checkpoint has a KV-shared tail
    /// (`num_kv_shared_layers > 0`) and nothing is being captured, the tail
    /// layers are fed only that row instead of the whole prompt: they write no
    /// K/V of their own, so their other rows exist only to be discarded. The
    /// returned hidden state then holds a single row; `None` (every caller
    /// except the two `*_last_*` prefill entries) leaves the forward
    /// byte-identical to before.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_speculative_sinks<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        capture_layer_ids: Option<&[usize]>,
        mut sinks: Option<&mut Gemma4SpeculativeSinks>,
        skip_final_norm: bool,
        bidirectional_block_ids: Option<&MlxArray>,
        left_padding: Option<&[i32]>,
        per_row_valid_end: Option<&[i32]>,
        keep_row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        #[cfg(test)]
        if let Some(s) = sinks.as_deref() {
            mtp_verify_log::record(s.mtp_verify);
        }
        // When `input_embeddings` is supplied (e.g. from the VLM path where
        // vision/audio features have already been merged into the embedding
        // stream), the caller is responsible for applying the
        // `sqrt(hidden_size)` embed scale to the text portion *before*
        // merging. Scaling here would double-scale the text tokens and
        // incorrectly scale image/audio features that are already in the
        // language-model embedding space..
        let mut h = if let Some(embeddings) = input_embeddings {
            mlxcel_core::copy(embeddings)
        } else {
            let embeds = self.embed_tokens.forward(input_ids);
            mlxcel_core::multiply_scalar(&embeds, (self.config.hidden_size as f32).sqrt())
        };

        let shape = mlxcel_core::array_shape(&h);
        let b = shape[0];
        let l = shape[1];

        let mut per_layer_inputs = if self.config.hidden_size_per_layer_input > 0 {
            // A caller-supplied tensor is the unprojected table lookup (media
            // ids read as 0); the projection of `h` is added to it here.
            let inputs = if let Some(inputs) = per_layer_inputs {
                mlxcel_core::copy(inputs)
            } else {
                self.get_per_layer_inputs(input_ids)
            };
            Some(self.project_per_layer_inputs(&h, Some(&inputs)))
        } else {
            None
        };

        // Ragged batched MTP (variable-length B>1 burst) threads the per-row
        // leading-padding column count so EVERY verify step masks each row's
        // `[0, left_padding[r])` resident prompt padding. Without this the
        // verify query attends the prompt's padding K/V (token 0) and breaks
        // greedy parity for the most-left-padded row (the error scales with
        // `left_padding[r]`). This MUST be honoured for single-token decode
        // steps (`l == 1`) too, not only multi-token verify blocks — the
        // padding stays resident in both the unbounded full-attention cache and
        // the MTP-buffered sliding cache, so an `l == 1` step that took the
        // `mask == None` fast path would silently attend it.
        let has_padding = left_padding
            .map(|lp| lp.iter().any(|&p| p > 0))
            .unwrap_or(false);

        // Divergent batched MTP verify round (issue #203): some row's logical
        // valid end lags the shared physical cache offset after mixed
        // speculative accepts. The finalize-side compaction
        // (`rollback_speculative_cache_divergent`) keeps each row's cache
        // content a contiguous prefix `[0, ve[r])`, so the exact per-row mask
        // is: padding `[0, lp[r])` and the stale gap `[ve[r], offset)` are
        // blocked, history `[lp[r], ve[r])` and the causal window prefix are
        // visible, with the sliding band evaluated at each row's LOGICAL
        // positions. Queries/keys rotate at per-row logical positions via
        // `rope_offsets` below. Uniform rounds (`ve[r] == offset` for every
        // row, always true until the first divergent accept) skip this branch
        // entirely and stay byte-identical to the pre-#203 path.
        let global_offset_pre = first_present_cache_offset(caches);
        // Per-batch-row verify (issue #2190): on the row-wise geometries a
        // B > 1 verify runs every row through the B = 1 linear verify's
        // kernels and physically drops each row's stale gap, so the divergent
        // mask machinery below is not used. `row_offsets[r]` is the row's
        // logical valid end, which is its RoPE offset.
        let row_offsets: Option<Vec<i32>> = self
            .batch_row_verify(b, mask, sinks.as_deref(), left_padding)
            .then(|| {
                per_row_valid_end
                    .map(<[i32]>::to_vec)
                    .unwrap_or_else(|| vec![global_offset_pre; b as usize])
            });
        let divergent_verify = mask.is_none()
            && row_offsets.is_none()
            && !mtp_divergent_fix_disabled()
            && per_row_valid_end
                .map(|ve| ve.iter().any(|&v| v != global_offset_pre))
                .unwrap_or(false);
        // Per-node RoPE positions for a draft-tree verify block. Cloned out
        // of the sinks up front because the sinks are borrowed mutably below,
        // and it is a handful of `i32` per round. `None` for every non-tree
        // caller, and for a linear tree the positions are the span itself, so
        // the attention path resolves it back to a single uniform rotation
        // (issue #1204).
        let tree_positions: Option<Vec<i32>> =
            sinks.as_ref().and_then(|s| s.tree_positions.clone());

        // Per-row context for the divergent verify path (issue #203): the
        // attention layers rotate queries/keys at per-row logical positions
        // and run attention per row over each row's exact contiguous K/V, so
        // no batch-level masks are needed (and the SDPA reduction matches the
        // row's standalone B = 1 run bitwise).
        let divergent_rows: Option<DivergentVerifyRows<'_>> = if divergent_verify {
            let ve = per_row_valid_end.expect("divergent_verify implies Some(per_row_valid_end)");
            tracing::debug!(
                l,
                o_pre = global_offset_pre,
                ?ve,
                ?left_padding,
                "gemma4 batched MTP divergent verify round"
            );
            let lp = match left_padding {
                Some(lp) => lp.to_vec(),
                None => vec![0; ve.len()],
            };
            Some(DivergentVerifyRows { ve, lp })
        } else {
            None
        };

        // A vision prefill past the dense-mask limit (issue #4472): keep the
        // dense `[l, l]` sliding mask out of memory entirely and hand each
        // sliding layer the block ids to build one `[chunk, k]` mask per query
        // chunk. Only the plain no-caller-mask prefill branch below qualifies.
        let vision_sliding = bidirectional_block_ids
            .filter(|_| {
                l > 1
                    && l > DENSE_PREFILL_MASK_MAX_TOKENS
                    && mlxcel_core::layers::vision_prefill_chunking_enabled()
                    && mask.is_none()
                    && per_row_valid_end.is_none()
                    && !has_padding
                    && divergent_rows.is_none()
                    && self.first_sliding_attention().is_some()
            })
            .map(|block_ids| VisionSlidingMask {
                block_ids,
                total_q: l,
            });

        let (global_mask, sliding_mask) = if let Some(ctx) = divergent_rows.as_ref() {
            let sliding_offset = first_cache_offset(caches, "sliding_attention");
            let window = self.config.sliding_window as i32;
            (
                Some(build_divergent_verify_mask(
                    l,
                    global_offset_pre,
                    ctx.ve,
                    &ctx.lp,
                    None,
                )),
                Some(build_divergent_verify_mask(
                    l,
                    sliding_offset,
                    ctx.ve,
                    &ctx.lp,
                    Some(window),
                )),
            )
        } else if let Some(mask) = mask {
            // A caller-supplied prefill mask (the server's
            // `create_padded_prefill_mask`) is chunk-local. For a model-owned-
            // cache batching model like Gemma 4 the scheduler builds it against
            // its dummy (offset-0) cache view, so during a chunked-prefill
            // CONTINUATION the mask's key axis is far shorter than the per-family
            // caches actually return for this chunk: the full-attention
            // `KVCache` returns `global_live_len + l` keys and the sliding
            // `RotatingKVCache` returns `min(sliding_live_len, window - 1) + l`.
            // Reusing that single short mask for BOTH families makes
            // `trim_mask_to_keys` discard it (mask shorter than keys), dropping
            // the causal / sliding-window alignment and collapsing sliding-
            // window Gemma 4 output into reserved `<unused...>` tokens (issue
            // #885). When the caller mask is too short for the returned keys,
            // rebuild BOTH masks from the caches' live windows exactly as the
            // non-caller `l > 1` branch below, so each family's mask key axis
            // matches its returned keys and chunked prefill is byte-identical to
            // unchunked prefill. A correctly-sized caller mask (cold batched
            // prefill, or a full prefill that adopted a prompt-cache prefix) is
            // preserved unchanged and cropped per family by `trim_mask_to_keys`.
            let mask_key_len = *mlxcel_core::array_shape(mask).last().unwrap_or(&0);
            let global_live_len = first_cache_live_len(caches, "full_attention");
            let sliding_live_len = first_cache_live_len(caches, "sliding_attention");
            let window = self.config.sliding_window as i32;
            let full_returned = global_live_len + l;
            let sliding_returned = sliding_live_len.min((window - 1).max(0)) + l;
            if l > 1 && mask_key_len < full_returned.max(sliding_returned) {
                (
                    Some(create_causal_mask(l, global_live_len)),
                    Some(create_sliding_window_prefill_mask(
                        l,
                        sliding_live_len,
                        window,
                    )),
                )
            } else {
                (
                    Some(mlxcel_core::copy(mask)),
                    Some(sliding_mask_from_caller(mask, l, sliding_live_len, window)),
                )
            }
        } else if has_padding {
            // Resident prompt padding present (ragged burst). Build per-row
            // left-padding-aware masks for ANY query width, including `l == 1`.
            //
            // These offsets stay monotonic (NOT `live_len`): this is the
            // batched-MTP regime, which never front-compacts either cache kind
            // (`slot_base == 0`, so `live_len == offset` here), and the same
            // offset value is the column-coordinate base that the
            // `per_row_valid_end` stale-gap masking below compares against
            // (`mask_stale_key_gap`). The `--max-kv-size` trim cannot reach
            // these model-owned caches, so there is no live/monotonic split to
            // reconcile on this path. See issue #430.
            let global_offset = first_cache_offset(caches, "full_attention");
            let sliding_offset = first_cache_offset(caches, "sliding_attention");
            let window = self.config.sliding_window as i32;
            let lp = left_padding.expect("has_padding implies Some");

            // Full attention: unbounded KVCache keeps the padding at columns
            // `[0, lp)` for the whole run; mask it with the plain left-padding
            // causal mask sized to the full key axis (`l + global_offset`).
            let global_mask = create_causal_mask_with_left_padding(l, global_offset, lp);

            // Sliding attention: the MTP rollback buffer (`buffer_size`) keeps
            // the cache *uncompacted* far past the bare `sliding_window` — its
            // logical capacity is `sliding_window + buffer_size` — so the
            // resident prompt padding survives at columns `[0, lp)` long after
            // `sliding_offset + l > sliding_window`. The previous gate
            // (`sliding_offset + l <= window` -> windowed-left-padding mask,
            // else a padding-UNAWARE plain windowed mask) therefore stopped
            // masking the padding exactly when it was still resident, leaking
            // `lp` padding keys into the most-padded row's window every verify
            // step. While the buffer has not compacted, the key axis is the full
            // `[0, sliding_offset + l)` (no eviction), so the windowed
            // left-padding mask — which enforces both the sliding-window band
            // (`tril(offset)` ∩ `triu(offset - window + 1)`) AND the `[0, lp)`
            // padding filter — is the correct mask for `sliding_offset + l >
            // window` too. The eligible regime (`max_prompt_len <=
            // sliding_window`, realistic output lengths) never reaches the
            // buffer-compaction point, so the full key axis always holds; if the
            // cache ever did compact, the oldest keys (padding first) would be
            // evicted and `trim_mask_to_keys` would crop the mask to the
            // surviving (padding-free) suffix.
            let sliding_mask = create_causal_mask_with_window_and_left_padding(
                l,
                sliding_offset,
                Some(window),
                lp,
            );
            (Some(global_mask), Some(sliding_mask))
        } else if l > 1 && per_row_valid_end.is_none() {
            // Text-only prefill / verify with no padding: see
            // [`text_prefill_masks`], which the pipeline stage model shares so
            // both run the same attention kernels (issue #2654).
            let window = self.config.sliding_window as i32;
            let (global_mask, sliding_mask) =
                text_prefill_masks(self.first_sliding_attention(), &h, caches, l, window);
            // A vision prefill keeps the text masks for the full-attention
            // layers (they stay causal, see the overlay below) and needs an
            // explicit sliding base for the image-block overlay.
            let sliding_mask = match bidirectional_block_ids {
                Some(_) if self.first_sliding_attention().is_some() && vision_sliding.is_none() => {
                    sliding_mask.or_else(|| {
                        Some(create_sliding_window_prefill_mask(
                            l,
                            first_cache_live_len(caches, "sliding_attention"),
                            window,
                        ))
                    })
                }
                _ => sliding_mask,
            };
            (global_mask, sliding_mask)
        } else if l > 1 {
            // Non-ragged prefill / multi-token verify: derive both masks from
            // the cache's live window (`live_len`), not the monotonic
            // `offset`. Under `--max-kv-size`, `trim_front` advances the
            // full-attention `KVCache`'s `live_start` while `offset` keeps
            // growing for RoPE, so `update_and_fetch` returns only `live_len`
            // keys; an `offset`-sized mask would be wider than the returned
            // K/V and trip `broadcast_shapes`. With no trim, `live_len ==
            // offset`, so this stays byte-identical to the pre-ragged
            // behaviour. See issue #430 (mirrors #419/#420, #421/#422).
            let global_live_len = first_cache_live_len(caches, "full_attention");
            let sliding_live_len = first_cache_live_len(caches, "sliding_attention");
            let window = self.config.sliding_window as i32;
            // Shared helper (hoisted in #410) gates the full mask on
            // `l > window && sliding_offset == 0`; the old local copy gated on
            // `l > window` alone. The gates differ only when
            // `l > window && sliding_offset > 0`. In that case RotatingKVCache
            // trims to exactly `window` keys, and `trim_mask_to_keys` crops the
            // full `[l, l+offset]` mask to its trailing `window` columns -- the
            // same band as the new clamped output (`q-l+1 <= k <= q-l+window`,
            // independent of offset). Old-trimmed equals new for every input,
            // so the migration is behaviour-preserving.
            (
                Some(create_causal_mask(l, global_live_len)),
                Some(create_sliding_window_prefill_mask(
                    l,
                    sliding_live_len,
                    window,
                )),
            )
        } else {
            // Ordinary single-token decode with no resident padding: the
            // attention kernels derive their own causal / windowed masks.
            (None, None)
        };

        // Per-row valid-length tail exclusion (issue #163). After divergent
        // accepts in a batched verify round, row `r`'s logical valid key end
        // `per_row_valid_end[r]` lags the physical cache offset (the global max),
        // so the offset-derived mask would let it attend the stale rejected-draft
        // K/V (full-attention `Cache::Standard`, never zeroed) and the zeroed
        // phantom tail (sliding `Cache::Rotating`) in `[ve[r], offset)`. The
        // B = 1 reference trims its cache exactly and has no such gap, so masking
        // the gap moves the batched logits onto the B = 1 semantics; it can only
        // improve parity. A uniform round (every `ve[r] == offset`, always true
        // for the first verify after prefill) is a byte-identical no-op.
        // (Skipped when the divergent branch above already built exact
        // per-row masks; the gap is part of those masks.)
        let (global_mask, sliding_mask) = if let Some(ve) = per_row_valid_end
            && !divergent_verify
        {
            // Full-attention family: the unbounded `Cache::Standard` keeps each
            // row's rejected-draft K/V resident at `[ve[r], global_offset)`.
            let global_offset = first_cache_offset(caches, "full_attention");
            let global_mask = if ve.iter().any(|&v| v < global_offset) {
                // Materialize the base when the fast branch left it `None`
                // (covers the `l == 1` (None, None) decode branch).
                let base = global_mask.unwrap_or_else(|| create_causal_mask(l, global_offset));
                Some(mask_stale_key_gap(&base, ve, global_offset))
            } else {
                global_mask
            };

            // Sliding family: only safe when the sliding mask's key axis is the
            // FULL uncompacted `[0, sliding_offset + l)` so column `k` maps 1:1
            // to logical key position `k`. That holds in (1) the `has_padding`
            // branch (the MTP rotating buffer never compacts in the eligible
            // regime) and (2) any branch with `sliding_offset + l <= window`
            // (the windowed mask is uncapped: `sliding_effective_offset ==
            // sliding_offset`, plus the materialize-from-None path). If the axis
            // may be capped we skip the sliding gap penalty and leave the
            // rotating cache's `zero_partial_accept_tail` to approximate it (the
            // eligible regime `max_prompt_len <= sliding_window` never caps).
            let sliding_offset = first_cache_offset(caches, "sliding_attention");
            let window = self.config.sliding_window as i32;
            let sliding_axis_full = has_padding || sliding_offset + l <= window;
            let sliding_mask = if sliding_axis_full && ve.iter().any(|&v| v < sliding_offset) {
                let base = sliding_mask.unwrap_or_else(|| {
                    create_causal_mask_with_window(l, sliding_offset, Some(window))
                });
                Some(mask_stale_key_gap(&base, ve, sliding_offset))
            } else {
                sliding_mask
            };

            (global_mask, sliding_mask)
        } else {
            (global_mask, sliding_mask)
        };

        // Gemma 4 blockwise bidirectional image overlay (issue #4273). When the
        // caller (the `gemma4` VLM or `gemma4_unified` runtime) supplies
        // per-position vision block ids during prefill, each image/video span
        // attends bidirectionally within itself on the sliding-attention
        // layers, bounded by the sliding window for keys behind the query.
        // Full-attention layers stay causal. This is the transformers rule
        // used by `generate` (`create_masks_for_vision_model`:
        // `AND(sliding_window, OR(causal, blockwise))` on sliding layers,
        // causal on full layers); first-token logits for the three candidate
        // rules are recorded in the issue #4273 PR. Text<->text, text<->vision
        // and cross-block pairs keep the base value. Decode (`l == 1`) leaves
        // the masks `None` and is unaffected.
        let (mut global_mask, mut sliding_mask) = match bidirectional_block_ids {
            Some(block_ids) if l > 1 && vision_sliding.is_none() => (
                global_mask,
                sliding_mask.as_ref().map(|m| {
                    overlay_block_bidirectional_windowed(
                        m.as_ref().unwrap(),
                        block_ids,
                        Some(self.config.sliding_window as i32),
                    )
                }),
            ),
            _ => (global_mask, sliding_mask),
        };

        // KV-shared tail trim (issue #2410). The last `num_kv_shared_layers`
        // layers read K/V from an earlier layer and write nothing to the
        // cache, so on a prefill that only needs one row's logits every other
        // prompt row still runs through the whole tail and is thrown away.
        // Trim the hidden state to the sampled row at the first shared layer.
        //
        // The decision needs only values that are available here: the trim is
        // skipped for batched input (right-padded batch prefill is out of
        // scope), for single-row input (nothing to drop), and for every
        // capture path (a hidden or shared-K/V sink, or explicit
        // `capture_layer_ids`) because those consumers expect full width. The
        // two families' masks are derived per family at the trim point below,
        // which is why a family whose plain masks are unavailable can still
        // decline the trim.
        let trim_row: Option<i32> = keep_row
            .filter(|_| !kv_shared_tail_trim_disabled())
            .filter(|_| vision_sliding.is_none())
            .filter(|&p| {
                self.config.num_kv_shared_layers > 0
                    && self.config.first_kv_shared_layer_idx() > 0
                    && b == 1
                    && l > 1
                    && p < l as usize
                    && sinks.is_none()
                    && capture_layer_ids.is_none_or(|ids| ids.is_empty())
                    && !has_padding
                    && per_row_valid_end.is_none()
                    && row_offsets.is_none()
                    && tree_positions.is_none()
            })
            .map(|p| p as i32);
        // Cache geometry the trimmed rows are masked against, sampled before
        // the layer loop because the loop holds a mutable borrow of `caches`.
        let trim_geometry = trim_row.map(|_| {
            (
                first_cache_offset(caches, "full_attention"),
                first_cache_live_len(caches, "full_attention"),
                first_cache_offset(caches, "sliding_attention"),
                first_cache_live_len(caches, "sliding_attention"),
            )
        });
        // Row offset the trimmed tail's shared layers rotate their queries at,
        // 0 until the trim actually commits at the first shared layer.
        let mut tail_row_offset = 0;

        let mut shared_kv_store: HashMap<usize, (UniquePtr<MlxArray>, UniquePtr<MlxArray>, i32)> =
            HashMap::new();
        let n_layers = self.layers.len();

        // Per-layer profiling: set `MLXCEL_PROFILE_PER_LAYER=1` to dump a
        // `[LAYER xx] type=... ms=...` line to stderr for every layer on
        // every call. Forces `eval` before and after each layer so the
        // measured times include all kernels queued inside that layer.
        // Distorts absolute decode throughput (short-circuits graph
        // fusion), so use it for relative per-layer breakdowns only.
        //
        // `MLXCEL_PROFILE_LAYER_SUBOPS=1` extends this by emitting a
        // `[SUBOP] layer=xx name=.. ms=..` line per sub-step inside the
        // layer (input_ln, self_attn, post_ln, MoE router/experts, etc.).
        let profile_per_layer = std::env::var("MLXCEL_PROFILE_PER_LAYER").is_ok();
        let profile_layer_build = std::env::var("MLXCEL_PROFILE_LAYER_BUILD").is_ok();
        let profile_subops = std::env::var("MLXCEL_PROFILE_LAYER_SUBOPS").is_ok();

        // Speculative-decoding capture. The `capture_set` mirrors
        // upstream's `set(capture_layer_ids)`; when non-empty the
        // `hidden_sink` is appended to inside the loop at each matching idx,
        // otherwise the sink receives the final pre-norm `h` after the loop.
        let capture_set: Option<std::collections::HashSet<usize>> =
            capture_layer_ids.map(|ids| ids.iter().copied().collect());
        let has_capture_layers = capture_set.as_ref().is_some_and(|s| !s.is_empty());

        let mut cur_l = l;
        let mut tail_trimmed = false;
        // The next layer's input norm of `h`, when the layer that produced `h`
        // computed it in its fused post-feed-forward kernel.
        let mut normed_h: Option<UniquePtr<MlxArray>> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            let mut shared_placeholder = SharedKvCachePlaceholder::default();
            let cache: &mut dyn CacheInterface = match caches[i].as_interface_opt() {
                Some(cache) => cache,
                None => &mut shared_placeholder,
            };

            // Commit the #2410 tail trim here, before any of the layer's
            // inputs are derived: from this layer on every remaining layer
            // reads its K/V from `shared_kv_store`, so the other prompt rows
            // have no consumer. The RoPE offset of the trimmed queries is
            // carried by `tail_row_offset` below so row `p` keeps its
            // absolute position.
            if !tail_trimmed
                && i == self.config.first_kv_shared_layer_idx()
                && layer.self_attn.is_kv_shared_layer
                && layer
                    .self_attn
                    .kv_shared_layer_index
                    .is_some_and(|ref_idx| shared_kv_store.contains_key(&ref_idx))
                && let (Some(p), Some(geometry)) = (trim_row, trim_geometry)
                && let Some((global_row, sliding_row)) = self.trimmed_tail_row_masks(
                    p,
                    l,
                    global_mask.as_ref().map(|m| m.as_ref().unwrap()),
                    sliding_mask.as_ref().map(|m| m.as_ref().unwrap()),
                    geometry,
                )
            {
                h = slice_axis(&h, 1, p, p + 1);
                normed_h = None;
                if let Some(inputs) = per_layer_inputs.as_mut() {
                    *inputs = slice_axis(inputs, 1, p, p + 1);
                }
                global_mask = global_row;
                sliding_mask = sliding_row;
                cur_l = 1;
                tail_row_offset = p;
                tail_trimmed = true;
                tracing::debug!(
                    layer = i,
                    keep_row = p,
                    prompt_rows = l,
                    "gemma4: trimmed the KV-shared tail to the sampled row"
                );
            }

            let mut shared_kv = None;

            if layer.self_attn.is_kv_shared_layer
                && let Some(ref_idx) = layer.self_attn.kv_shared_layer_index
                && let Some((keys, values, ref_offset)) = shared_kv_store.get(&ref_idx)
            {
                cache.set_offset(*ref_offset + tail_row_offset);
                shared_kv = Some((keys.as_ref().unwrap(), values.as_ref().unwrap()));
            }

            let local_mask = match layer.layer_type.as_str() {
                "full_attention" => global_mask.as_ref().map(|m| m.as_ref().unwrap()),
                _ => sliding_mask.as_ref().map(|m| m.as_ref().unwrap()),
            };
            // Only the sliding family takes the chunked vision overlay; a
            // full-attention layer keeps its plain causal mask.
            let layer_vision = match layer.layer_type.as_str() {
                "full_attention" => None,
                _ => vision_sliding,
            };

            let layer_input = per_layer_inputs.as_ref().map(|inputs| {
                slice_layer_input(
                    inputs,
                    i as i32,
                    b,
                    cur_l,
                    self.config.hidden_size_per_layer_input as i32,
                )
            });

            let pre_offset = cache.offset();
            let layer_start = if profile_per_layer {
                mlxcel_core::eval(&h);
                Some(std::time::Instant::now())
            } else {
                None
            };
            let layer_build_start = if profile_layer_build {
                Some(std::time::Instant::now())
            } else {
                None
            };
            // The fused norm is bit-identical to the next layer's own
            // `input_layernorm` (same launch shape and reduction as MLX's
            // kernel). Not handed to the layer that may trim the tail first
            // (its input changes shape there), nor across the per-row verify
            // path.
            let next_norm = self.layers.get(i + 1).and_then(|next| {
                let trims = trim_row.is_some() && i + 1 == self.config.first_kv_shared_layer_idx();
                (!trims && row_offsets.is_none() && !profile_per_layer)
                    .then_some(&next.input_layernorm)
            });
            let normed_input = normed_h.take();
            let (next_h, stored_kv, next_normed) = if let Some(offsets) = row_offsets.as_deref() {
                let (next_h, stored_kv, inexact) = layer.forward_verify_rows(
                    &h,
                    cache,
                    layer_input.as_ref().map(|arr| arr.as_ref().unwrap()),
                    shared_kv,
                    offsets,
                    i,
                );
                if inexact && let Some(s) = sinks.as_mut() {
                    s.row_verify_inexact = true;
                }
                (next_h, stored_kv, None)
            } else {
                layer.forward_with_profile(
                    &h,
                    local_mask,
                    cache,
                    layer_input.as_ref().map(|arr| arr.as_ref().unwrap()),
                    shared_kv,
                    i,
                    profile_subops,
                    divergent_rows.as_ref(),
                    tree_positions.as_deref(),
                    sinks.as_ref().is_some_and(|s| s.mtp_verify)
                        && (mask.is_none() || tree_positions.is_some())
                        && verify_attention::linear_verify_layout(
                            b,
                            tree_positions.as_deref(),
                            has_padding || divergent_verify,
                        ),
                    sinks.as_ref().is_some_and(|s| s.capture_probe),
                    normed_input,
                    next_norm,
                    layer_vision,
                )
            };
            h = next_h;
            normed_h = next_normed;
            if let Some(start) = layer_build_start {
                eprintln!(
                    "[LAYER_BUILD {:02}] type={} seq_len={} ms={:.3}",
                    i,
                    layer.layer_type,
                    cur_l,
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
            if let Some(start) = layer_start {
                mlxcel_core::eval(&h);
                eprintln!(
                    "[LAYER {:02}] type={} seq_len={} ms={:.3}",
                    i,
                    layer.layer_type,
                    cur_l,
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }

            if let Some((keys, values)) = stored_kv {
                shared_kv_store.insert(i, (keys, values, pre_offset));
            }

            // Per-layer hidden capture (`return_hidden` with explicit
            // `capture_layer_ids`). Mirrors upstream Python's
            // `if hidden_sink is not None and idx in capture_set:
            //     hidden_sink.append(h)`. `mlxcel_core::copy` is a shallow
            // MLX-array clone — it does not allocate device memory or
            // promote dtype.
            if has_capture_layers
                && let Some(s) = sinks.as_mut()
                && let Some(sink) = s.hidden_sink.as_mut()
                && let Some(set) = capture_set.as_ref()
                && set.contains(&i)
            {
                sink.push(mlxcel_core::copy(&h));
            }

            pipeline_hint(&h, i, n_layers);
        }

        // Final hidden capture (`return_hidden=True` without
        // `capture_layer_ids`). Matches HF's
        // `_can_record_outputs={"hidden_states": Gemma4TextDecoderLayer}`
        // contract — last decoder layer output captured BEFORE the final
        // RMSNorm, in the model's native dtype.
        if !has_capture_layers
            && let Some(s) = sinks.as_mut()
            && let Some(sink) = s.hidden_sink.as_mut()
        {
            sink.push(mlxcel_core::copy(&h));
        }

        // Shared K/V capture (`return_shared_kv=True`). The Rust path stores
        // K/V only on the LAST non-KV-shared layer of each type (i.e. the
        // sources that all KV-shared layers reference) — exactly the slabs
        // the Gemma 4 MTP drafter binds against. Iterate `shared_kv_store`
        // (small: at most two entries) and key the sink by the source
        // layer's type string (`"full_attention"` / `"sliding_attention"`).
        // The store is drained so we move ownership of the K/V handles into
        // the sink rather than paying for a redundant `mlxcel_core::copy`.
        if let Some(s) = sinks.as_mut()
            && let Some(sink) = s.shared_kv_sink.as_mut()
        {
            for (idx, (keys, values, _ref_offset)) in shared_kv_store.drain() {
                let layer_type = self.config.layer_type(idx).to_string();
                sink.insert(layer_type, (keys, values));
            }
        }

        if skip_final_norm {
            h
        } else {
            let normalized = self.norm.forward(&h);
            if sinks.as_ref().is_some_and(|s| s.capture_probe) {
                probe_trace::capture(n_layers, "final", "final norm", &normalized);
            }
            normalized
        }
    }

    pub(crate) fn get_per_layer_inputs(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let embedded = self
            .embed_tokens_per_layer
            .as_ref()
            .expect("Gemma4 per-layer embeddings missing")
            .forward(input_ids);
        let embedded = mlxcel_core::multiply_scalar(
            &embedded,
            (self.config.hidden_size_per_layer_input as f32).sqrt(),
        );

        let shape = mlxcel_core::array_shape(input_ids);
        mlxcel_core::reshape(
            &embedded,
            &[
                shape[0],
                shape[1],
                self.config.num_hidden_layers as i32,
                self.config.hidden_size_per_layer_input as i32,
            ],
        )
    }

    pub(crate) fn project_per_layer_inputs(
        &self,
        inputs_embeds: &MlxArray,
        per_layer_inputs: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let projected = self
            .per_layer_model_projection
            .as_ref()
            .expect("Gemma4 per_layer_model_projection missing")
            .forward(inputs_embeds);
        let projected = mlxcel_core::multiply_scalar(&projected, self.per_layer_projection_scale);
        let shape = mlxcel_core::array_shape(inputs_embeds);
        let projected = mlxcel_core::reshape(
            &projected,
            &[
                shape[0],
                shape[1],
                self.config.num_hidden_layers as i32,
                self.config.hidden_size_per_layer_input as i32,
            ],
        );
        let projected = self
            .per_layer_projection_norm
            .as_ref()
            .expect("Gemma4 per_layer_projection_norm missing")
            .forward(&projected);

        if let Some(per_layer_inputs) = per_layer_inputs {
            let sum = mlxcel_core::add(&projected, per_layer_inputs);
            mlxcel_core::multiply_scalar(&sum, std::f32::consts::FRAC_1_SQRT_2)
        } else {
            projected
        }
    }

    pub fn from_weights(
        weights: &WeightMap,
        config: &TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        // Every cache builder casts `sliding_window` to the `RotatingKVCache`
        // size; a zero or over-`i32::MAX` window fails the load instead
        // (issue #2790). A config with no sliding layer keeps any window.
        crate::models::model_owned::cache_window(
            "Gemma 4",
            config.sliding_window,
            config
                .layer_types
                .iter()
                .any(|layer_type| layer_type != "full_attention"),
        )?;
        let embed_tokens = UnifiedEmbedding::from_weights(
            weights,
            &format!("{}.embed_tokens", prefix),
            config.group_size(),
            config.bits(),
        )?;

        let embed_tokens_per_layer = if config.hidden_size_per_layer_input > 0 {
            Some(UnifiedEmbedding::from_weights(
                weights,
                &format!("{}.embed_tokens_per_layer", prefix),
                config.group_size(),
                config.bits(),
            )?)
        } else {
            None
        };

        let per_layer_projection_scale = (config.hidden_size as f32).powf(-0.5);
        let per_layer_model_projection = if config.hidden_size_per_layer_input > 0 {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{}.per_layer_model_projection", prefix),
                config.group_size(),
                config.bits(),
            )?)
        } else {
            None
        };

        let per_layer_projection_norm = if config.hidden_size_per_layer_input > 0 {
            Some(RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{}.per_layer_projection_norm.weight", prefix),
                )?,
                config.rms_norm_eps,
            ))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::from_weights(
                weights,
                config,
                layer_idx,
                &format!("{}.layers.{}", prefix, layer_idx),
            )?);
        }

        let norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{}.norm.weight", prefix))?,
            config.rms_norm_eps,
        );

        Ok(Self {
            embed_tokens,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_scale,
            per_layer_projection_norm,
            layers,
            norm,
            config: config.clone(),
        })
    }

    pub(crate) fn make_caches(&self) -> Vec<Cache> {
        self.make_caches_with_modes(None)
    }

    pub(crate) fn make_caches_with_modes(&self, modes: Option<&KvCacheLayerModes>) -> Vec<Cache> {
        self.config
            .layer_types
            .iter()
            .enumerate()
            .map(|(idx, layer_type)| {
                if layer_type == "full_attention" {
                    let mode = modes
                        .map(|modes| modes.mode_for_layer(idx))
                        .unwrap_or(KVCacheMode::Fp16);
                    Cache::Standard(KVCache::new_with_mode(mode))
                } else {
                    let window = self.config.sliding_window as i32;
                    let mode = modes.map_or(KVCacheMode::Fp16, |modes| {
                        modes.rotating_mode_for_layer(idx, window)
                    });
                    Cache::Rotating(RotatingKVCache::new_with_mode(window, mode))
                }
            })
            .collect()
    }
}

/// Safety valve for the issue #203 divergent-round batched MTP machinery
/// (per-row logical RoPE + exact per-row masks + compacting rollback).
/// `MLXCEL_MTP_DISABLE_DIVERGENT_FIX=1` restores the pre-#203 behavior
/// (shared-physical-offset rotation + #163 stale-gap masks + global-max
/// trim). Used by the parity gates to validate that a structural positional
/// defect fails the jitter-aware parity check, and as an operational escape
/// hatch for the opt-in batched MTP paths.
pub(crate) fn mtp_divergent_fix_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("MLXCEL_MTP_DISABLE_DIVERGENT_FIX")
            .ok()
            .as_deref()
            == Some("1")
    })
}

/// Build the exact per-row additive attention mask for a DIVERGENT batched
/// MTP verify round (issue #203).
///
/// Layout model (maintained by `rollback_speculative_cache_divergent`): row
/// `r`'s cache content is a contiguous valid prefix `[0, ve[r])` (physical
/// slot == logical position, with `[0, lp[r])` being resident prompt
/// padding), followed by a stale gap `[ve[r], offset)`, followed by the
/// current verify window at physical `[offset, offset + l)` whose token `j`
/// sits at the row's LOGICAL position `ve[r] + j`.
///
/// Query `j` of row `r` (logical position `q_pos = ve[r] + j`) may attend:
/// - history keys `k in [lp[r], ve[r])` (logical position == `k`), subject to
///   the sliding band `k > q_pos - window` when `window` is `Some`;
/// - window keys `k in [offset, offset + j]` (logical position
///   `ve[r] + (k - offset)`), always inside the band for `l <= window`.
///
/// Everything else (leading padding, the stale gap, future window keys) is
/// `-inf`. Returns a `[B, 1, l, offset + l]` f32 additive mask.
pub(crate) fn build_divergent_verify_mask(
    l: i32,
    offset: i32,
    per_row_valid_end: &[i32],
    left_padding: &[i32],
    window: Option<i32>,
) -> UniquePtr<MlxArray> {
    mlxcel_core::utils::build_divergent_row_mask(l, offset, per_row_valid_end, left_padding, window)
}

/// Offset of the first per-layer cache regardless of attention family.
///
/// The batched MTP regime keeps every family's offset in lockstep (one
/// logical token count), but a model may lack one family entirely (a
/// sliding-only synthetic fixture has no `full_attention` cache, for which
/// [`first_cache_offset`] would return a spurious `0`). Layer 0 is never a
/// KV-shared placeholder, so its cache carries the real offset.
pub(crate) fn first_present_cache_offset<C: Gemma4LayerCache>(caches: &[C]) -> i32 {
    caches
        .first()
        .map(Gemma4LayerCache::layer_offset)
        .unwrap_or(0)
}

pub(crate) fn first_cache_offset<C: Gemma4LayerCache>(caches: &[C], layer_type: &str) -> i32 {
    for cache in caches {
        if let Some(offset) = cache.offset_for_type(layer_type) {
            return offset;
        }
    }
    0
}

/// Live-window length of the first cache of `layer_type`: the number of prior
/// keys the next `update_and_fetch` keeps in front of the new ones, before
/// the append's own `window - 1` clamp.
///
/// This is the mask-sizing companion to [`first_cache_offset`]: prefill masks
/// must be sized from the live window, not the monotonic `offset`. Under
/// `--max-kv-size`, `trim_front` advances a full-attention `KVCache`'s
/// `live_start` while `offset` keeps growing for RoPE, so the cache returns
/// only `live_len = offset - live_start` keys; a mask sized from `offset`
/// would be wider than the returned K/V and trip `broadcast_shapes` (issue
/// #430). With no trim (`live_start == 0`), this equals
/// [`first_cache_offset`] for the full-attention family.
///
/// For a `Rotating` (sliding) cache the answer is `visible_len()`, not
/// `seq_len()`. `seq_len()` is the physical buffer length, which runs ahead of
/// `offset` in two states Gemma 4 reaches: after a decode step, because
/// `update_in_place` grows the buffer by `step` (256) slots, and after a
/// truncated snapshot restore (or a rollback of an unbuffered cache), because
/// `trim` rewinds `offset` and leaves the buffer as it was. A multi-token
/// append concatenates only the `visible_len()` prior keys, in FP16
/// (`update_concat`) and Turbo4Asym (`update_turbo4_concat`) storage alike,
/// so a `seq_len()`-sized mask carried surplus leading key columns. Before
/// #1793 the turbo append returned the whole physical buffer, more keys than
/// this live length, so `trim_mask_to_keys` discarded the mask (with a
/// warning) instead of cropping it. #430 read `seq_len()` on the assumption
/// that it reported the live window; #1335 showed it does not, and #1764
/// switched this lookup over. The old value never crashed Gemma 4 because
/// `attend` crops every mask to the trailing key columns
/// (`trim_mask_to_keys`), and that crop of the too-wide band equals the band
/// sized here value for value
/// (`pre_fix_sliding_mask_right_crop_is_the_visible_band`).
///
/// RoPE/position bookkeeping and the batched-MTP `per_row_valid_end`
/// coordinate math keep using [`first_cache_offset`] (the monotonic value).
///
/// Used by: Gemma 4 (`Gemma4TextModel::forward_with_speculative_sinks` and the
/// pipeline-parallel `Gemma4StageModel::execute_hidden` prefill masks).
pub(crate) fn first_cache_live_len<C: Gemma4LayerCache>(caches: &[C], layer_type: &str) -> i32 {
    for cache in caches {
        if let Some(live_len) = cache.live_len_for_type(layer_type) {
            return live_len;
        }
    }
    0
}

/// [`mlxcel_core::window_sdpa::sliding_caches_kv_dtype`] over this model's
/// sliding (`Rotating`) caches. Used by: `sliding_prefill_plans_native`
/// (issue #2621).
pub(crate) fn sliding_caches_kv_dtype<C: Gemma4LayerCache>(
    caches: &[C],
    activation_dtype: i32,
) -> Option<i32> {
    mlxcel_core::window_sdpa::sliding_caches_kv_dtype(
        caches.iter().filter_map(Gemma4LayerCache::as_rotating),
        activation_dtype,
    )
}

pub(crate) fn slice_layer_input(
    layer_inputs: &MlxArray,
    layer_idx: i32,
    batch: i32,
    seq_len: i32,
    hidden_size: i32,
) -> UniquePtr<MlxArray> {
    let sliced = mlxcel_core::slice(
        layer_inputs,
        &[0, 0, layer_idx, 0],
        &[batch, seq_len, layer_idx + 1, hidden_size],
    );
    mlxcel_core::squeeze_axis(&sliced, 2)
}

/// Quantization schemes mlxcel can actually dequantize: MLX-native affine plus
/// the block-float families. Anything else uses a packing mlxcel does not
/// implement.
///
/// Borrowed from the core rather than re-listed here (issue #973). This used to
/// be a private copy of the same four values, which is one list too many: the
/// core one is what every loader enforces, so a private copy could only ever
/// drift into accepting a mode the loaders reject or the reverse. `quant_method`
/// is checked against it too, since a `quant_method` naming an MLX-native scheme
/// is the same statement as a `mode` naming it.
const SUPPORTED_QUANT_SCHEMES: [&str; 4] = mlxcel_core::layers::SUPPORTED_QUANTIZATION_MODES;

/// Longest text-only prefill that still builds the dense `[l, l + offset]`
/// f32 prefill masks. Above this, the mask pair is left `None` and `attend`
/// routes through `causal_attention`'s causal / sliding-window flag paths,
/// avoiding the O(L^2) retained masks entirely (issue #672). 4096 keeps every
/// dense mask under ~64 MiB and leaves short-context behavior byte-identical.
const DENSE_PREFILL_MASK_MAX_TOKENS: i32 = 4096;

/// Whether a text-only sliding-layer prefill of `l` rows after
/// `sliding_live_len` live keys plans the native window route (issue #2621).
/// `sliding_attn` is the first sliding layer's attention (the head counts and
/// head dim come from it); with no sliding layer the plan is never native.
/// When it is, the forward leaves the sliding mask `None` and `attend` takes
/// `causal_attention`'s over-window branch, which applies the band natively
/// or, should the per-layer decision decline, through the same full-width
/// mask this model built before.
///
/// The K/V dtype comes from the sliding caches ([`sliding_caches_kv_dtype`]):
/// a `Turbo4Asym` ring returns FP16 under bf16 activations, which MLX
/// promotes to float32 and serves from its graph fallback at head dim 256, so
/// the plan says legacy and the mask is built once per forward rather than
/// once per sliding layer. Sliding caches that disagree (Boundary-V keeps the
/// outer layers at FP16) also plan legacy.
fn sliding_prefill_plans_native<C: Gemma4LayerCache>(
    sliding_attn: Option<&Attention>,
    h: &MlxArray,
    caches: &[C],
    l: i32,
    sliding_live_len: i32,
    window: i32,
) -> bool {
    let Some(attn) = sliding_attn else {
        return false;
    };
    let activation_dtype = mlxcel_core::array_dtype(h);
    let Some(kv_dtype) = sliding_caches_kv_dtype(caches, activation_dtype) else {
        return false;
    };
    let shape = mlxcel_core::window_sdpa::WindowSdpaShape::prefill(
        mlxcel_core::array_shape(h)[0],
        attn.n_heads,
        attn.n_kv_heads,
        l,
        mlxcel_core::window_sdpa::rotating_prefill_key_len(l, sliding_live_len, window),
        attn.head_dim,
        activation_dtype,
    )
    .with_kv_dtype(kv_dtype);
    mlxcel_core::window_sdpa::plan(
        &shape,
        window,
        mlxcel_core::window_sdpa::WindowSdpaExtras::default(),
    )
    .is_native()
}

/// The `(global, sliding)` masks of a prefill of `l > 1` rows with no caller
/// mask, no resident padding and no per-row valid ends. A vision prefill
/// (issue #4273) starts from these masks too: its full-attention layers keep
/// them, and its sliding layers get a dense band for the image-block overlay.
///
/// Both masks would be plain bottom-right causal while every live key is
/// inside the window, so both stay `None` and `attend` takes MLX's maskless
/// causal SDPA (mlx-lm passes `"causal"` for `N <= window`). Full-attention
/// layers always qualify. A sliding layer keeps a dense band only once the
/// live keys outgrow the window and the native window route is not planned
/// ([`sliding_prefill_plans_native`]).
///
/// Above [`DENSE_PREFILL_MASK_MAX_TOKENS`] both stay `None` regardless, so
/// `attend` routes through `causal_attention`'s flag paths instead of
/// shipping dense `[l, l + offset]` f32 masks through every layer. At 32k
/// tokens the two retained masks alone are ~8 GiB and their construction
/// transients more, on top of the O(heads*L^2) score materialization they
/// used to feed (issue #672). Semantics are unchanged: full-attention layers
/// (`window_size == 0`) take the bottom-right-aligned causal path, and
/// sliding layers the over-window prefill path, which builds the same
/// `create_causal_mask_with_window_full(l, offset, window)` mask per layer as
/// a transient instead of retaining it for the whole forward.
///
/// The single-process forward and the pipeline stage model both build their
/// masks here. When the stage built explicit masks instead, its layers took
/// the masked SDPA kernels while the dense model took the maskless ones, and
/// remote pipeline logits drifted from dense logits (issue #2654). A stage
/// without a sliding layer passes `sliding_attn = None` and gets `(None,
/// None)` without building anything (#2694).
///
/// Used by: `Gemma4TextModel::forward_with_speculative_sinks`,
/// `Gemma4StageModel::execute_hidden`.
fn text_prefill_masks<C: Gemma4LayerCache>(
    sliding_attn: Option<&Attention>,
    h: &MlxArray,
    caches: &[C],
    l: i32,
    window: i32,
) -> (Option<UniquePtr<MlxArray>>, Option<UniquePtr<MlxArray>>) {
    if l > DENSE_PREFILL_MASK_MAX_TOKENS {
        return (None, None);
    }
    // A pipeline stage whose layers are all full attention has no sliding
    // layer to feed a sliding mask to; building one would only allocate an
    // `[l, l]` mask that no layer reads (#2694). The dense model always has a
    // sliding layer, so this is the stage path only.
    if sliding_attn.is_none() {
        return (None, None);
    }
    let sliding_live_len = first_cache_live_len(caches, "sliding_attention");
    let sliding_mask = if sliding_live_len + l <= window
        || sliding_prefill_plans_native(sliding_attn, h, caches, l, sliding_live_len, window)
    {
        None
    } else {
        Some(create_sliding_window_prefill_mask(
            l,
            sliding_live_len,
            window,
        ))
    };
    (None, sliding_mask)
}

/// `MLXCEL_GEMMA4_NO_KV_SHARED_TAIL_TRIM=1` disables the issue #2410 trim,
/// matching the `MLXCEL_*` kill switches the rest of the Gemma 4 runtime keeps
/// for A/B traces of a branch that should be numerically neutral.
/// The server prefills a cohort of concurrent prompts as one `[B, L]`
/// forward; `MLXCEL_GEMMA4_COHORT_PREFILL=0` turns that off. Off by default
/// until Step 81 of the Gemma 4 sm_100 report: on its own it lowered c=8
/// throughput by about 5% (Step 59), because a wave's first request was
/// prefilled alone and every later wave stayed split. With the idle-wake
/// admission window (Step 80) and the cohort prefill caps, c=8 512x128 went
/// from about 811 to 844.5 tok/s and 2048x128 from 211.6 to 388.5 tok/s.
pub(crate) fn cohort_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLXCEL_GEMMA4_COHORT_PREFILL").as_deref() != Ok("0"))
}

fn kv_shared_tail_trim_disabled() -> bool {
    std::env::var("MLXCEL_GEMMA4_NO_KV_SHARED_TAIL_TRIM").as_deref() == Ok("1")
}

/// Cut a prefill mask down to its single query row `p` (issue #2410).
///
/// The text model builds 2-D `[queries, keys]` masks and passes caller masks
/// through unchanged, so the query axis is the second-to-last one in both
/// layouts. Slicing that axis leaves the key axis untouched: row `p` of a
/// causal or windowed mask already states exactly which keys the trimmed
/// query may see.
fn slice_mask_query_row(mask: &MlxArray, p: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(mask);
    let axis = (shape.len() as i32 - 2).max(0) as usize;
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[axis] = p;
    stops[axis] = p + 1;
    mlxcel_core::slice(mask, &starts, &stops)
}

/// Rebuild the additive mask of one query row at absolute position `q_pos`
/// over `key_len` retained keys, whose column `k` is logical key position `k`.
///
/// Used by: [`trimmed_family_row_mask`] when a family's plain prefill mask is
/// `None` (the dense full-attention path and the within-window sliding path).
/// The output is the same `0 / -inf` f32 additive mask the dense builders
/// produce, at one row instead of `[query_len, key_len]`.
fn single_query_row_mask(q_pos: i32, key_len: i32, window: Option<i32>) -> UniquePtr<MlxArray> {
    let keys = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, key_len, 1), &[1, key_len]);
    let query = mlxcel_core::from_slice_i32(&[q_pos], &[1, 1]);
    let mut allowed = mlxcel_core::less_equal(&keys, &query);
    if let Some(window) = window {
        let lowest = mlxcel_core::from_slice_i32(&[q_pos - window + 1], &[1, 1]);
        allowed = mlxcel_core::logical_and(&allowed, &mlxcel_core::greater_equal(&keys, &lowest));
    }
    let attend = mlxcel_core::from_slice_f32(&[0.0], &[1, 1]);
    let blocked = mlxcel_core::from_slice_f32(&[f32::NEG_INFINITY], &[1, 1]);
    mlxcel_core::where_cond(&allowed, &attend, &blocked)
}

/// Row mask of one attention family for the #2410 trimmed tail, or `None`
/// when the trim cannot be reproduced exactly for this family.
///
/// `Some(None)` means the family needs no mask at all: either its plain mask
/// does not exist and the sampled row is the last one (the retained-key causal
/// / windowed decode path is exactly that row), or every key is full length
/// and the one-row attention path is already correct. `None` means the caller
/// must leave the whole tail untrimmed.
fn trimmed_family_row_mask(
    mask: Option<&MlxArray>,
    q_pos: i32,
    key_len: i32,
    full_length_keys: bool,
    p: i32,
    query_len: i32,
) -> Option<Option<UniquePtr<MlxArray>>> {
    if let Some(mask) = mask {
        return Some(Some(slice_mask_query_row(mask, p)));
    }
    if p + 1 == query_len {
        return Some(None);
    }
    if !full_length_keys || key_len <= 0 {
        return None;
    }
    Some(Some(single_query_row_mask(q_pos, key_len, None)))
}

/// Whether a `quantization_config` object declares NVIDIA ModelOpt NVFP4:
/// `quant_method: "modelopt"`, `quant_algo: "NVFP4"` or `"W4A16_NVFP4"` (the
/// same weight format with the activations left unquantized), and every config
/// group's weights 4-bit float at group size 16, the `{weight, weight_scale,
/// weight_scale_2}` triplet layout the sanitize layer repacks at load.
///
/// A ModelOpt `MIXED_PRECISION` export (`quant_method` `modelopt_fp4`) counts
/// too when every `quantized_layers` entry is NVFP4, W4A16_NVFP4, MXFP8 or
/// per-tensor FP8 ([`crate::models::modelopt_mixed_precision`], issues #3437
/// and #3201).
///
/// Used by: [`validate_quantization_scheme`], and `load_text_weights` /
/// `modelopt_nvfp4_group_size` in `src/models/sanitize.rs`, which apply the
/// same repack to every text family (issue #2351), and Raon1Mini
pub(crate) fn is_modelopt_nvfp4(obj: &serde_json::Value) -> bool {
    use crate::models::modelopt_mixed_precision as mixed;
    if mixed::is_mixed_precision_declaration(obj) {
        return mixed::mixed_precision_mxfp8_layers(obj).is_ok();
    }
    let method = obj
        .get("quant_method")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_ascii_lowercase());
    if method.as_deref() != Some("modelopt") {
        return false;
    }

    let algo = obj
        .get("quant_algo")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_ascii_lowercase());
    // `W4A16_NVFP4` is the same weight format with unquantized activations:
    // the triplets on disk are identical, and activations are not this
    // loader's concern.
    if !matches!(algo.as_deref(), Some("nvfp4" | "w4a16_nvfp4")) {
        return false;
    }

    let Some(groups) = obj.get("config_groups").and_then(|v| v.as_object()) else {
        return false;
    };
    !groups.is_empty()
        && groups.values().all(|group| {
            group
                .get("weights")
                .and_then(|weights| {
                    let bits = weights.get("num_bits").and_then(|v| v.as_i64())?;
                    let group_size = weights.get("group_size").and_then(|v| v.as_i64())?;
                    let ty = weights
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    Some(bits == 4 && group_size == 16 && ty == "float")
                })
                .unwrap_or(false)
        })
}

/// Validate that a model's declared quantization scheme is one mlxcel supports,
/// before any weights are loaded (issue #467).
///
/// MLX-native quantization records only `{group_size, bits}` (optionally a
/// `mode` naming a block-float family); it never carries a `quant_method`.
/// External / QAT formats such as OptiQ, AWQ, or GPTQ tag themselves with a
/// `quant_method` (or a non-affine `mode`) whose on-disk packing does not match
/// the affine layout the loader assumes. Dequantizing one as affine collapses
/// the logits and produces the degenerate, repeating output reported in issue
/// #467, so reject it here with an actionable message that names the format
/// instead of serving garbage. The narrow exception is NVIDIA ModelOpt NVFP4:
/// Gemma 4 checkpoints store explicit `{weight, weight_scale, weight_scale_2}`
/// triplets that the sanitize layer repacks to MLX affine 4-bit at load time.
///
/// Inspects the top-level and `text_config`-nested `quantization` /
/// `quantization_config` objects. Pure over the parsed config JSON so the
/// policy is unit-testable without a model on disk.
///
/// The `mode` half of this is no longer gemma4-shaped and delegates to
/// [`mlxcel_core::layers::validate_quantization_mode`] (issue #973), which every
/// quantizing family now enforces at load. What stays here is the
/// `quant_method` policy: the external-format rejection this function was added
/// for and the ModelOpt NVFP4 exception that the gemma4 sanitize layer repacks.
pub(crate) fn validate_quantization_scheme(config: &serde_json::Value) -> Result<(), String> {
    fn unsupported(raw: &str, location: &str, key: &str) -> String {
        format!(
            "Unsupported quantization scheme '{raw}' declared at {location}.{key}. \
             mlxcel supports MLX-native affine and block-float (mxfp4 / nvfp4 / mxfp8) \
             quantization only; external formats such as OptiQ / AWQ / GPTQ use a \
             different packing that would dequantize to degenerate output. Re-export the \
             model to an MLX affine quantization (mlx_lm.convert / mlx-vlm) before serving."
        )
    }

    fn check_obj(obj: &serde_json::Value, location: &str) -> Result<(), String> {
        // `mode` delegates to the core allowlist so this guard and the loaders
        // cannot disagree about the same config (issue #973). The comparison
        // there is exact, which is deliberately stricter than the normalized one
        // still applied to `quant_method` below: `mode` is a string MLX itself
        // parses byte-for-byte, so accepting `" Affine"` here would only mean
        // storing and forwarding a spelling the kernel then throws on. An empty
        // `mode` is rejected on the same grounds; "not declared" is the absent
        // key, which every config reader resolves to `"affine"` on its own.
        if let Some(raw) = obj.get("mode").and_then(|v| v.as_str())
            && mlxcel_core::layers::validate_quantization_mode(raw).is_err()
        {
            return Err(unsupported(raw, location, "mode"));
        }

        // `quant_method` is a gemma4-shaped policy rather than a mode: it is the
        // #467 external-format guard (OptiQ / AWQ / GPTQ) plus the ModelOpt
        // NVFP4 exception, and it never reaches an MLX kernel, so it keeps the
        // permissive normalization it has always had. The accepted set is still
        // the core one, so the two cannot name different schemes.
        if let Some(raw) = obj.get("quant_method").and_then(|v| v.as_str()) {
            let norm = raw.trim().to_ascii_lowercase();
            let accepted = norm.is_empty()
                || SUPPORTED_QUANT_SCHEMES.contains(&norm.as_str())
                || (matches!(norm.as_str(), "modelopt" | "modelopt_fp4") && is_modelopt_nvfp4(obj));
            if !accepted {
                return Err(unsupported(raw, location, "quant_method"));
            }
        }
        Ok(())
    }

    let null = serde_json::Value::Null;
    let text_config = config.get("text_config").unwrap_or(&null);
    for (root, root_name) in [(config, "config"), (text_config, "text_config")] {
        for qkey in ["quantization", "quantization_config"] {
            if let Some(obj) = root.get(qkey)
                && obj.is_object()
            {
                check_obj(obj, &format!("{root_name}.{qkey}"))?;
            }
        }
    }
    Ok(())
}

pub struct Gemma4Model {
    pub(crate) text_model: Gemma4TextModel,
    pub(crate) config: TextConfig,
    pub(crate) eos_token_ids: Vec<i32>,
    _weight_backing: super::sanitize::Gemma4WeightBacking,
}

impl Gemma4Model {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        Self::load_weights_as(model_dir.as_ref(), false)
    }

    /// [`Self::load`] with every 16-bit float weight widened to f32, so the
    /// whole forward and its KV cache run in f32: a reference that tells bf16
    /// rounding from a defect. Widening the input alone does not do it, since
    /// MLX's CUDA build promotes bf16 with f32 to bf16.
    ///
    /// Used by: the paged classic decode parity test (issue #4331).
    #[doc(hidden)]
    pub fn load_widened_to_f32<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        Self::load_weights_as(model_dir.as_ref(), true)
    }

    fn load_weights_as(model_dir: &Path, widen_to_f32: bool) -> Result<(Self, ModelArgs), String> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        args.validate_text_config()?;
        let config_value: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse sanitized config.json: {}", e))?;

        // Refuse unsupported external quantization formats (OptiQ / AWQ / GPTQ)
        // up front rather than dequantizing them as affine and serving
        // degenerate output (issue #467).
        validate_quantization_scheme(&config_value)?;

        super::switch_layers::with_owned_stack_cache(
            |materialized| {
                let is_quantized = super::sanitize::config_has_quantization_metadata(&config_value);
                let (mut weights, weight_backing) = if is_quantized {
                    super::sanitize::load_gemma4_text_weights_with_backing(model_dir)?
                } else {
                    (
                        super::sanitize::load_text_weights_tracked(
                            model_dir,
                            None,
                            materialized,
                            None,
                        )?,
                        super::sanitize::Gemma4WeightBacking::default(),
                    )
                };
                if is_quantized {
                    super::sanitize::sanitize_gemma4_nvfp4_weights(
                        &mut weights,
                        Some(&config_value),
                        materialized,
                    )?;
                }
                // Strip k_proj/v_proj/k_norm entries for KV-shared layers so the
                // model constructor does not attempt to allocate them.  This applies
                // on all loader paths including the quantized text-only path above,
                // which bypasses load_text_weights and therefore does not
                // benefit from the strip already embedded in that function.
                crate::models::strip_gemma4_kv_shared_weights(&mut weights, &config_value);
                crate::models::sanitize_tied_embeddings(&mut weights, &config_value);
                if widen_to_f32 {
                    use mlxcel_core::dtype;
                    for weight in weights.values_mut() {
                        if matches!(
                            mlxcel_core::array_dtype(weight),
                            dtype::BFLOAT16 | dtype::FLOAT16
                        ) {
                            *weight = mlxcel_core::astype(weight, dtype::FLOAT32);
                            mlxcel_core::eval(weight);
                        }
                    }
                }
                let mut model = Self::from_weights(&weights, &args)?;
                model._weight_backing = weight_backing;

                Ok((model, args))
            },
            std::convert::identity,
        )
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate_text_config()?;
        let config = args.text_args();
        let text_model = Gemma4TextModel::from_weights(weights, &config, "language_model.model")?;
        let eos_token_ids = {
            let eos = args.eos_token_ids();
            if eos.is_empty() {
                vec![1, 106, 50]
            } else {
                eos
            }
        };

        Ok(Self {
            text_model,
            config,
            eos_token_ids,
            _weight_backing: super::sanitize::Gemma4WeightBacking::default(),
        })
    }

    fn forward_with_caches_and_embeddings<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let hidden =
            self.text_model
                .forward(input_ids, input_embeddings, caches, mask, per_layer_inputs);
        self.project(&hidden)
    }

    /// [`Self::forward_with_caches_and_embeddings`] variant that projects only
    /// the `last_pos` hidden row through the LM head, for prefill callers that
    /// sample a single position.
    ///
    /// With `vocab_size = 262144`, full-sequence logits at a 32k-token prefill
    /// are ~17 GiB in f16 and `final_logit_softcapping` materializes a second
    /// copy; slicing the hidden state first bounds both to `[batch, 1, vocab]`
    /// (issue #672). The KV caches are updated by the full text forward
    /// exactly as before; only the LM-head projection width changes.
    ///
    /// On a KV-shared checkpoint the text forward also trims its shared tail
    /// to `last_pos` (issue #2410), so the returned hidden state may hold that
    /// one row instead of the whole prompt.
    fn forward_last_with_caches_and_embeddings<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.text_model.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            None,
            None,
            false,
            None,
            None,
            None,
            Some(last_pos),
        );
        let row = if mlxcel_core::array_shape(&hidden)[1] == 1 {
            0
        } else {
            last_pos
        };
        self.logits_at(&hidden, row)
    }

    /// Logits of a cold, unmasked multi-row prefill at the positions `rows`
    /// selects.
    ///
    /// One position shared by every row takes the single-request path, which
    /// also trims a KV-shared tail to it (issue #2410). Rows that end at
    /// different positions (a right-padded cohort) run the whole text forward.
    ///
    /// Used by: Gemma 4 batched prefill (`forward_layer_state_with_vlm_inputs`).
    fn forward_cohort_with_caches<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        rows: RowSelection<'_>,
    ) -> UniquePtr<MlxArray> {
        if let Some(last_pos) = rows.shared() {
            return self.forward_last_with_caches_and_embeddings(
                input_ids, None, caches, None, None, last_pos,
            );
        }
        let hidden = self.text_model.forward(input_ids, None, caches, None, None);
        self.project(&select_rows(hidden, rows))
    }

    /// [`Self::project`] of the `last_pos` row of `hidden` only.
    fn logits_at(&self, hidden: &MlxArray, last_pos: usize) -> UniquePtr<MlxArray> {
        self.project(&mlxcel_core::generate::logits_at_position(hidden, last_pos))
    }

    /// Tied LM head plus the optional final-logit softcap. Both are
    /// per-position operations, so a selected row equals the same row of the
    /// full-sequence logits.
    fn project(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        #[cfg(test)]
        super::prefill_test_support::record_projected_rows(mlxcel_core::array_shape(hidden)[1]);
        let mut logits = self.text_model.embed_tokens.as_linear(hidden);
        if let Some(cap) = self.config.final_logit_softcapping {
            logits = mlxcel_core::compiled_softcap(&logits, cap);
        }
        logits
    }

    /// [`Self::forward_unified_with_caches_and_embeddings`] variant that
    /// projects only the `last_pos` hidden row through the LM head.
    fn forward_unified_last_with_caches_and_embeddings<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        bidirectional_block_ids: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.text_model.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            None,
            None,
            false,
            bidirectional_block_ids,
            None,
            None,
            Some(last_pos),
        );
        let row = if mlxcel_core::array_shape(&hidden)[1] == 1 {
            0
        } else {
            last_pos
        };
        self.logits_at(&hidden, row)
    }

    /// Gemma 4 / Gemma 4 Unified embeddings forward with the optional
    /// blockwise bidirectional vision overlay. Forwards
    /// `bidirectional_block_ids` (per-position image/video span ids; `None`
    /// for fully-causal prefill) into the text model so a vision span attends
    /// bidirectionally within itself during prefill.
    fn forward_unified_with_caches_and_embeddings<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        bidirectional_block_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.text_model.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            None,
            None,
            false,
            bidirectional_block_ids,
            None,
            None,
            None,
        );
        let mut logits = self.text_model.embed_tokens.as_linear(&hidden);
        if let Some(cap) = self.config.final_logit_softcapping {
            logits = mlxcel_core::compiled_softcap(&logits, cap);
        }
        logits
    }

    /// Sink-aware variant of [`Self::forward_with_caches_and_embeddings`]
    /// used by the Gemma 4 MTP target path. Delegates the
    /// transformer pass to
    /// [`Gemma4TextModel::forward_with_speculative_sinks`] then applies
    /// the embedding tied LM head + optional final-logit softcap exactly
    /// like the non-sink path — so callers get bit-identical logits when
    /// `sinks` is `None`.
    ///
    /// Used by: [`Gemma4Wrapper::forward_with_speculative_sinks`].
    #[allow(clippy::too_many_arguments)]
    fn forward_with_caches_and_speculative_sinks<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        mask: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        capture_layer_ids: Option<&[usize]>,
        sinks: Option<&mut Gemma4SpeculativeSinks>,
        left_padding: Option<&[i32]>,
        per_row_valid_end: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        let batch = mlxcel_core::array_shape(input_embeddings.unwrap_or(input_ids))[0];
        let row_verify =
            self.text_model
                .batch_row_verify(batch, mask, sinks.as_deref(), left_padding);
        let hidden = self.text_model.forward_with_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            capture_layer_ids,
            sinks,
            false,
            None,
            left_padding,
            per_row_valid_end,
            None,
        );
        // A per-batch-row verify also projects each row through the LM head
        // on its own, so the head's matmul sees the B = 1 row count.
        let mut logits = if row_verify {
            verify_rows::per_row(&hidden, |row| self.text_model.embed_tokens.as_linear(row))
        } else {
            self.text_model.embed_tokens.as_linear(&hidden)
        };
        if let Some(cap) = self.config.final_logit_softcapping {
            logits = mlxcel_core::compiled_softcap(&logits, cap);
        }
        logits
    }

    /// Prefill one chunk into `caches` and project only its last row through
    /// the LM head, the classic serving prefill shape. Shared by the B = 1 and
    /// batched MTP prefills on the row-wise geometries.
    fn prefill_last_logits_with_sinks<C: Gemma4LayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        sinks: Option<&mut Gemma4SpeculativeSinks>,
    ) -> UniquePtr<MlxArray> {
        let hidden = self.text_model.forward_with_speculative_sinks(
            input_ids, None, caches, None, None, None, sinks, false, None, None, None, None,
        );
        let last = mlxcel_core::array_shape(input_ids)[1] as usize - 1;
        self.logits_at(&hidden, last)
    }

    /// Apply the Gemma 4 final norm to a pre-norm decoder hidden state.
    ///
    /// Used by: Gemma 4 MTP drafter hidden preparation.
    fn speculative_draft_hidden(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.text_model.norm.forward(hidden)
    }

    pub(crate) fn make_caches(&self) -> Vec<Cache> {
        self.text_model.make_caches()
    }

    pub(crate) fn make_caches_with_modes(&self, modes: &KvCacheLayerModes) -> Vec<Cache> {
        self.text_model.make_caches_with_modes(Some(modes))
    }
}

pub(crate) struct Gemma4StageModel {
    filter: LayerFilter,
    embed_tokens: Option<UnifiedEmbedding>,
    embed_tokens_per_layer: Option<UnifiedEmbedding>,
    per_layer_model_projection: Option<UnifiedLinear>,
    per_layer_projection_scale: f32,
    per_layer_projection_norm: Option<RMSNorm>,
    layers: Vec<(usize, DecoderLayer)>,
    norm: Option<RMSNorm>,
    config: TextConfig,
    final_logit_softcapping: Option<f32>,
    _weight_backing: super::sanitize::Gemma4WeightBacking,
}

impl Gemma4StageModel {
    pub(crate) fn load(
        model_dir: &Path,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        args.validate_text_config()?;
        let config_value: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse sanitized config.json: {}", e))?;

        // Refuse unsupported external quantization formats (OptiQ / AWQ / GPTQ)
        // up front rather than dequantizing them as affine and serving
        // degenerate output (issue #467).
        validate_quantization_scheme(&config_value)?;

        super::switch_layers::with_owned_stack_cache(
            |materialized| {
                let is_quantized = super::sanitize::config_has_quantization_metadata(&config_value);
                let (mut weights, weight_backing) = if is_quantized {
                    super::sanitize::load_gemma4_text_weights_with_backing(model_dir)?
                } else {
                    (
                        super::sanitize::load_text_weights_tracked(
                            model_dir,
                            None,
                            materialized,
                            Some(filter),
                        )?,
                        super::sanitize::Gemma4WeightBacking::default(),
                    )
                };
                if is_quantized {
                    drop_experts_outside_stage(&mut weights, filter);
                    super::sanitize::sanitize_gemma4_nvfp4_weights(
                        &mut weights,
                        Some(&config_value),
                        materialized,
                    )?;
                }
                // Strip k_proj/v_proj/k_norm entries for KV-shared layers so the
                // model constructor does not attempt to allocate them.  Required on
                // the quantized path because load_gemma4_text_weights_with_backing
                // does not run the strip internally.
                crate::models::strip_gemma4_kv_shared_weights(&mut weights, &config_value);
                crate::models::sanitize_tied_embeddings(&mut weights, &config_value);
                let mut effective_filter = filter.clone();
                if filter.has_lm_head {
                    effective_filter.has_embedding = true;
                }
                filter_weight_map(&mut weights, &effective_filter);
                Self::from_filtered_weights(&weights, &args, filter, stage_index, weight_backing)
            },
            std::convert::identity,
        )
    }

    pub(crate) fn from_filtered_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        filter: &LayerFilter,
        stage_index: usize,
        weight_backing: super::sanitize::Gemma4WeightBacking,
    ) -> Result<Self, String> {
        args.validate_text_config()?;
        let config = args.text_args();
        // Same load-time window check as `Gemma4TextModel::from_weights`:
        // the stage cache builder casts `sliding_window` too (issue #2790).
        crate::models::model_owned::cache_window(
            "Gemma 4",
            config.sliding_window,
            config
                .layer_types
                .iter()
                .any(|layer_type| layer_type != "full_attention"),
        )?;
        let prefix = "language_model.model";

        let embed_tokens = if filter.has_embedding || filter.has_lm_head {
            Some(UnifiedEmbedding::from_weights(
                weights,
                &format!("{}.embed_tokens", prefix),
                config.group_size(),
                config.bits(),
            )?)
        } else {
            None
        };

        let embed_tokens_per_layer =
            if filter.has_embedding && config.hidden_size_per_layer_input > 0 {
                Some(UnifiedEmbedding::from_weights(
                    weights,
                    &format!("{}.embed_tokens_per_layer", prefix),
                    config.group_size(),
                    config.bits(),
                )?)
            } else {
                None
            };

        let per_layer_projection_scale = (config.hidden_size as f32).powf(-0.5);
        let per_layer_model_projection =
            if filter.has_embedding && config.hidden_size_per_layer_input > 0 {
                Some(UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.per_layer_model_projection", prefix),
                    config.group_size(),
                    config.bits(),
                )?)
            } else {
                None
            };

        let per_layer_projection_norm =
            if filter.has_embedding && config.hidden_size_per_layer_input > 0 {
                Some(RMSNorm::new(
                    get_weight_copy(
                        weights,
                        &format!("{}.per_layer_projection_norm.weight", prefix),
                    )?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            };

        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            let layer = DecoderLayer::from_weights(
                weights,
                &config,
                layer_idx,
                &format!("{}.layers.{}", prefix, layer_idx),
            )?;
            if layer.self_attn.is_kv_shared_layer
                && let Some(shared_idx) = layer.self_attn.kv_shared_layer_index
                && !filter.layer_range.contains(&shared_idx)
            {
                return Err(format!(
                    "stage {} cannot host Gemma4 layer {} because it shares KV with layer {} outside range {}..{}",
                    stage_index,
                    layer_idx,
                    shared_idx,
                    filter.layer_range.start,
                    filter.layer_range.end
                ));
            }
            layers.push((layer_idx, layer));
        }

        if layers.is_empty() {
            return Err(format!(
                "stage {} did not load any layers from range {}..{}",
                stage_index, filter.layer_range.start, filter.layer_range.end
            ));
        }

        let norm = if filter.has_lm_head {
            Some(RMSNorm::new(
                get_weight_copy(weights, &format!("{}.norm.weight", prefix))?,
                config.rms_norm_eps,
            ))
        } else {
            None
        };

        Ok(Self {
            filter: filter.clone(),
            embed_tokens,
            embed_tokens_per_layer,
            per_layer_model_projection,
            per_layer_projection_scale,
            per_layer_projection_norm,
            layers,
            norm,
            final_logit_softcapping: config.final_logit_softcapping,
            config,
            _weight_backing: weight_backing,
        })
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn make_caches(&self) -> Vec<Cache> {
        self.layers
            .iter()
            .map(|(layer_idx, _)| {
                if self.config.layer_type(*layer_idx) == "full_attention" {
                    Cache::Standard(KVCache::new())
                } else {
                    Cache::Rotating(RotatingKVCache::new(self.config.sliding_window as i32))
                }
            })
            .collect()
    }

    pub(crate) fn execute_from_token_ids(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Cache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        let mut hidden = self
            .embed_tokens
            .as_ref()
            .ok_or_else(|| {
                "stage does not host embeddings; hidden-state input required".to_string()
            })?
            .forward(input_ids);
        hidden = mlxcel_core::multiply_scalar(&hidden, (self.config.hidden_size as f32).sqrt());

        let stage_inputs = if self.config.hidden_size_per_layer_input > 0 {
            let raw_inputs = self.get_per_layer_inputs(input_ids)?;
            let projected = self.project_per_layer_inputs(
                hidden.as_ref().unwrap(),
                Some(raw_inputs.as_ref().unwrap()),
            )?;
            Some(projected)
        } else {
            None
        };
        let local_inputs = stage_inputs.as_ref().map(|inputs| {
            self.slice_layer_input_range(inputs.as_ref().unwrap(), self.filter.layer_range.clone())
        });
        let downstream_inputs = stage_inputs.as_ref().and_then(|inputs| {
            if self.filter.layer_range.end >= self.config.num_hidden_layers {
                None
            } else {
                Some(self.slice_layer_input_range(
                    inputs.as_ref().unwrap(),
                    self.filter.layer_range.end..self.config.num_hidden_layers,
                ))
            }
        });

        self.execute_hidden(
            hidden,
            local_inputs.as_ref(),
            downstream_inputs,
            caches,
            last_pos,
        )
    }

    pub(crate) fn execute_from_hidden_states(
        &self,
        packed_hidden: UniquePtr<MlxArray>,
        caches: &mut [Cache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if self.filter.has_embedding {
            return Err("entry stage expects token IDs, not hidden states".to_string());
        }

        let (hidden, local_inputs, downstream_inputs) =
            self.unpack_stage_hidden(packed_hidden.as_ref().unwrap())?;
        self.execute_hidden(
            hidden,
            local_inputs.as_ref(),
            downstream_inputs,
            caches,
            last_pos,
        )
    }

    /// `last_pos` asks the final stage to project only that hidden row through
    /// the norm, LM head and softcap (#3081); a non-final stage ignores it.
    fn execute_hidden(
        &self,
        mut hidden: UniquePtr<MlxArray>,
        local_per_layer_inputs: Option<&UniquePtr<MlxArray>>,
        downstream_inputs: Option<UniquePtr<MlxArray>>,
        caches: &mut [Cache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if caches.len() != self.layers.len() {
            return Err(format!(
                "stage cache count mismatch: expected {}, got {}",
                self.layers.len(),
                caches.len()
            ));
        }

        let shape = mlxcel_core::array_shape(hidden.as_ref().unwrap());
        let batch = shape[0];
        let seq_len = shape[1];

        // The masks the single-process text forward builds for the same
        // prefill, so every layer runs the same attention kernels as the
        // dense model (issue #2654). Decode derives its own masks.
        let (global_mask, sliding_mask) = if seq_len > 1 {
            text_prefill_masks(
                self.layers
                    .iter()
                    .find(|(_, layer)| layer.layer_type != "full_attention")
                    .map(|(_, layer)| &layer.self_attn),
                hidden.as_ref().unwrap(),
                caches,
                seq_len,
                self.config.sliding_window as i32,
            )
        } else {
            (None, None)
        };

        let mut shared_kv_store: HashMap<usize, (UniquePtr<MlxArray>, UniquePtr<MlxArray>, i32)> =
            HashMap::new();
        let n_layers = self.layers.len();

        for (local_idx, (global_idx, layer)) in self.layers.iter().enumerate() {
            let cache = caches[local_idx].as_interface();
            let mut shared_kv = None;

            if layer.self_attn.is_kv_shared_layer
                && let Some(ref_idx) = layer.self_attn.kv_shared_layer_index
            {
                let (keys, values, ref_offset) =
                    shared_kv_store.get(&ref_idx).ok_or_else(|| {
                        format!(
                            "stage missing shared KV source layer {} for Gemma4 layer {}",
                            ref_idx, global_idx
                        )
                    })?;
                cache.set_offset(*ref_offset);
                shared_kv = Some((keys.as_ref().unwrap(), values.as_ref().unwrap()));
            }

            let local_mask = match layer.layer_type.as_str() {
                "full_attention" => global_mask.as_ref().map(|m| m.as_ref().unwrap()),
                _ => sliding_mask.as_ref().map(|m| m.as_ref().unwrap()),
            };

            let layer_input = local_per_layer_inputs.as_ref().map(|inputs| {
                slice_layer_input(
                    inputs.as_ref().unwrap(),
                    local_idx as i32,
                    batch,
                    seq_len,
                    self.config.hidden_size_per_layer_input as i32,
                )
            });

            let pre_offset = cache.offset();
            let (next_hidden, stored_kv) = layer.forward(
                hidden.as_ref().unwrap(),
                local_mask,
                cache,
                layer_input.as_ref().map(|arr| arr.as_ref().unwrap()),
                shared_kv,
            );
            hidden = next_hidden;

            if let Some((keys, values)) = stored_kv {
                shared_kv_store.insert(*global_idx, (keys, values, pre_offset));
            }

            pipeline_hint(&hidden, local_idx, n_layers);
        }

        if let Some(norm) = &self.norm {
            let hidden = match last_pos {
                Some(pos) => {
                    mlxcel_core::generate::logits_at_position(hidden.as_ref().unwrap(), pos)
                }
                None => hidden,
            };
            let hidden = norm.forward(hidden.as_ref().unwrap());
            let mut logits = self
                .embed_tokens
                .as_ref()
                .ok_or_else(|| "final Gemma4 stage missing embeddings".to_string())?
                .as_linear(&hidden);
            if let Some(cap) = self.final_logit_softcapping {
                logits = mlxcel_core::compiled_softcap(&logits, cap);
            }
            return Ok(StageExecutionOutput::Logits(logits));
        }

        Ok(StageExecutionOutput::HiddenStates(
            self.pack_hidden_for_downstream(hidden.as_ref().unwrap(), downstream_inputs.as_ref())?,
        ))
    }

    fn get_per_layer_inputs(&self, input_ids: &MlxArray) -> Result<UniquePtr<MlxArray>, String> {
        let embedded = self
            .embed_tokens_per_layer
            .as_ref()
            .ok_or_else(|| "Gemma4 per-layer embeddings missing".to_string())?
            .forward(input_ids);
        let embedded = mlxcel_core::multiply_scalar(
            &embedded,
            (self.config.hidden_size_per_layer_input as f32).sqrt(),
        );
        let shape = mlxcel_core::array_shape(input_ids);
        Ok(mlxcel_core::reshape(
            &embedded,
            &[
                shape[0],
                shape[1],
                self.config.num_hidden_layers as i32,
                self.config.hidden_size_per_layer_input as i32,
            ],
        ))
    }

    fn project_per_layer_inputs(
        &self,
        inputs_embeds: &MlxArray,
        per_layer_inputs: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let projected = self
            .per_layer_model_projection
            .as_ref()
            .ok_or_else(|| "Gemma4 per_layer_model_projection missing".to_string())?
            .forward(inputs_embeds);
        let projected = mlxcel_core::multiply_scalar(&projected, self.per_layer_projection_scale);
        let shape = mlxcel_core::array_shape(inputs_embeds);
        let projected = mlxcel_core::reshape(
            &projected,
            &[
                shape[0],
                shape[1],
                self.config.num_hidden_layers as i32,
                self.config.hidden_size_per_layer_input as i32,
            ],
        );
        let projected = self
            .per_layer_projection_norm
            .as_ref()
            .ok_or_else(|| "Gemma4 per_layer_projection_norm missing".to_string())?
            .forward(&projected);

        Ok(if let Some(per_layer_inputs) = per_layer_inputs {
            let sum = mlxcel_core::add(&projected, per_layer_inputs);
            mlxcel_core::multiply_scalar(&sum, std::f32::consts::FRAC_1_SQRT_2)
        } else {
            projected
        })
    }

    fn pack_hidden_for_downstream(
        &self,
        hidden: &MlxArray,
        downstream_inputs: Option<&UniquePtr<MlxArray>>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let Some(downstream_inputs) = downstream_inputs else {
            return Ok(mlxcel_core::copy(hidden));
        };

        let aux_shape = mlxcel_core::array_shape(downstream_inputs.as_ref().unwrap());
        let flat_aux = mlxcel_core::reshape(
            downstream_inputs.as_ref().unwrap(),
            &[aux_shape[0], aux_shape[1], aux_shape[2] * aux_shape[3]],
        );
        Ok(mlxcel_core::concatenate(hidden, &flat_aux, -1))
    }

    /// Last-axis width of the hidden states this stage receives from
    /// upstream. With per-layer inputs, every upstream stage appends the
    /// per-layer inputs of all layers from this stage on to the hidden state
    /// ([`Self::pack_hidden_for_downstream`]), so the width is
    /// `hidden_size + (num_hidden_layers - layer_range.start) *
    /// hidden_size_per_layer_input`; otherwise it is `hidden_size`.
    pub(crate) fn inbound_activation_width(&self) -> u64 {
        let hidden_size = self.config.hidden_size as u64;
        let per_layer = self.config.hidden_size_per_layer_input as u64;
        if per_layer == 0 {
            return hidden_size;
        }
        let remaining_layers = self
            .config
            .num_hidden_layers
            .saturating_sub(self.filter.layer_range.start) as u64;
        hidden_size + remaining_layers * per_layer
    }

    fn unpack_stage_hidden(
        &self,
        packed_hidden: &MlxArray,
    ) -> Result<
        (
            UniquePtr<MlxArray>,
            Option<UniquePtr<MlxArray>>,
            Option<UniquePtr<MlxArray>>,
        ),
        String,
    > {
        if self.config.hidden_size_per_layer_input == 0 {
            return Ok((mlxcel_core::copy(packed_hidden), None, None));
        }

        let shape = mlxcel_core::array_shape(packed_hidden);
        let batch = shape[0];
        let seq_len = shape[1];
        let hidden_size = self.config.hidden_size as i32;
        let remaining_layers =
            (self.config.num_hidden_layers - self.filter.layer_range.start) as i32;
        let hidden = slice_axis(packed_hidden, -1, 0, hidden_size);
        let flat_aux = slice_axis(
            packed_hidden,
            -1,
            hidden_size,
            self.inbound_activation_width() as i32,
        );
        let aux = mlxcel_core::reshape(
            &flat_aux,
            &[
                batch,
                seq_len,
                remaining_layers,
                self.config.hidden_size_per_layer_input as i32,
            ],
        );
        let local_layers = self.filter.num_layers() as i32;
        let local_inputs = self.slice_layer_input_range(&aux, 0..local_layers as usize);
        let downstream_inputs =
            if local_layers < remaining_layers {
                Some(self.slice_layer_input_range(
                    &aux,
                    local_layers as usize..remaining_layers as usize,
                ))
            } else {
                None
            };
        Ok((hidden, Some(local_inputs), downstream_inputs))
    }

    fn slice_layer_input_range(
        &self,
        inputs: &MlxArray,
        range: std::ops::Range<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs);
        mlxcel_core::slice(
            inputs,
            &[0, 0, range.start as i32, 0],
            &[
                shape[0],
                shape[1],
                range.end as i32,
                self.config.hidden_size_per_layer_input as i32,
            ],
        )
    }
}

/// Wrapper for [`Gemma4Model`] implementing [`LanguageModel`].
///
/// Gemma 4 is scheduler-owned (issue #3324, ADR 0010): a sequence's sliding,
/// global and KV-shared (`LayerState::Empty`) slots are the [`LayerState`]
/// vector its pool entry holds, built by [`LanguageModel::make_layer_state`]
/// and handed to [`LanguageModel::forward_layer_state`]. The wrapper keeps
/// only the id-less fallback slot a bare `forward` (CLI / benchmarks /
/// offline MTP) runs on.
pub struct Gemma4Wrapper {
    model: Gemma4Model,
    /// State of the id-less single-sequence run (a bare `forward`, offline
    /// CLI MTP and benchmarks), which no pool entry backs.
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
    /// Whether an FP16 scheduler sequence is stored as paged blocks (issue
    /// #3256). Off only in tests that drive the ring snapshot path.
    paged_sliding: bool,
}

impl Gemma4Wrapper {
    pub fn new(model: Gemma4Model) -> Self {
        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let fallback = RefCell::new(Self::build_layer_state(&model, &kv_cache_layer_modes));
        Self {
            model,
            fallback,
            kv_cache_layer_modes,
            // Test builds keep the paged storage on whatever the environment
            // says; the default and its off switch are covered by
            // `paged_sliding_state_default_from`'s own test.
            paged_sliding: cfg!(test) || mlxcel_core::memory::paged_sliding_state_default(),
        }
    }

    /// Keep FP16 scheduler sequences on the ring storage and its snapshot
    /// path, as quantized ones are. Used by the snapshot tests.
    #[cfg(test)]
    pub(crate) fn without_paged_sliding(mut self) -> Self {
        self.paged_sliding = false;
        self
    }

    /// What layer `layer_idx` keeps: `None` for E-series KV-shared layers,
    /// `Full` for full-attention layers, and `Sliding` for sliding layers.
    fn layer_kind(config: &TextConfig, layer_idx: usize) -> LayerStateKind {
        if config.is_kv_shared_layer(layer_idx) {
            LayerStateKind::None
        } else if config.layer_type(layer_idx) == "full_attention" {
            LayerStateKind::Full
        } else {
            LayerStateKind::sliding(config.sliding_window as i32)
        }
    }

    /// Paged KV geometry of the first `num_layers` layers of `config`
    /// (issue #3664). Mirrors [`Self::layer_kind`] for the kind and the
    /// attention constructor for the per-layer head count and head dim.
    pub(crate) fn paged_geometry(
        config: &TextConfig,
        num_layers: usize,
    ) -> Vec<mlxcel_core::cache::PagedLayerGeometry> {
        use mlxcel_core::cache::PagedLayerGeometry;
        (0..num_layers)
            .map(|layer_idx| {
                let n_kv_heads = config.num_kv_heads_for_layer(layer_idx).max(0) as usize;
                let head_dim = config.head_dim_for_layer(layer_idx).max(0) as usize;
                match Self::layer_kind(config, layer_idx) {
                    LayerStateKind::Full => PagedLayerGeometry::full(n_kv_heads, head_dim),
                    LayerStateKind::Sliding { window } => {
                        PagedLayerGeometry::sliding(window.max(0) as usize, n_kv_heads, head_dim)
                    }
                    _ => PagedLayerGeometry::no_storage(),
                }
            })
            .collect()
    }

    /// Fresh scheduler-owned state for every layer under `modes`.
    fn build_layer_state(model: &Gemma4Model, modes: &KvCacheLayerModes) -> Vec<LayerState> {
        let config = &model.text_model.config;
        (0..model.text_model.layers.len())
            .map(|layer_idx| {
                let kind = Self::layer_kind(config, layer_idx);
                let mode = match &kind {
                    LayerStateKind::Sliding { window } => {
                        modes.rotating_mode_for_layer(layer_idx, *window)
                    }
                    _ => modes.mode_for_layer(layer_idx),
                };
                LayerState::new(&kind, mode)
            })
            .collect()
    }

    fn make_configured_caches(&self) -> Vec<Cache> {
        self.model
            .make_caches_with_modes(&self.kv_cache_layer_modes)
    }

    /// Run `f` over `state` when supplied (a scheduler sequence's pool state),
    /// or over the wrapper's id-less fallback slot when `None`.
    fn with_layer_state<R>(
        &self,
        state: Option<&mut [LayerState]>,
        f: impl FnOnce(&mut [LayerState]) -> R,
    ) -> R {
        match state {
            Some(state) => f(state),
            None => f(&mut self.fallback.borrow_mut()),
        }
    }

    /// A `KVCache`-slice entry reached with a scheduler sequence id. The
    /// engine forwards a scheduler-owned sequence through
    /// `forward_layer_state`, so this is a caller that bypassed the pool.
    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Gemma 4 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    /// Reset the wrapper's fallback cache slot (the id-less slot a bare
    /// `forward` uses) to a fresh, empty set of layer states.
    ///
    /// Used by: `set_kv_cache_layer_modes` (rebuild under the new modes) and
    /// `reset_runtime_state` (bare single-row runs outside an engine
    /// sequence).
    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() =
            Self::build_layer_state(&self.model, &self.kv_cache_layer_modes);
    }

    /// Forward one scheduler-owned row with optional VLM `per_layer_inputs`
    /// and image `bidirectional_block_ids` (Gemma 4 VLM and Unified).
    fn forward_layer_state_row(
        &self,
        input_ids: &MlxArray,
        request: &LayerStateForward<'_>,
        state: &mut [LayerState],
        per_layer_inputs: Option<&MlxArray>,
        bidirectional_block_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match (bidirectional_block_ids, request.last_pos) {
            (Some(block_ids), Some(last_pos)) => {
                self.model.forward_unified_last_with_caches_and_embeddings(
                    input_ids,
                    request.input_embeddings,
                    state,
                    request.mask,
                    per_layer_inputs,
                    Some(block_ids),
                    last_pos,
                )
            }
            (Some(block_ids), None) => self.model.forward_unified_with_caches_and_embeddings(
                input_ids,
                request.input_embeddings,
                state,
                request.mask,
                per_layer_inputs,
                Some(block_ids),
            ),
            (None, Some(last_pos)) => self.model.forward_last_with_caches_and_embeddings(
                input_ids,
                request.input_embeddings,
                state,
                request.mask,
                per_layer_inputs,
                last_pos,
            ),
            (None, None) => self.model.forward_with_caches_and_embeddings(
                input_ids,
                request.input_embeddings,
                state,
                request.mask,
                per_layer_inputs,
            ),
        }
    }

    /// Scheduler-owned forward with optional VLM side inputs
    /// (`per_layer_inputs` and image `bidirectional_block_ids`).
    ///
    /// Used by: `Gemma4Wrapper::forward_layer_state`,
    /// `Gemma4VLModel::forward_layer_state`, and
    /// `Gemma4UnifiedModel::forward_layer_state`.
    pub(crate) fn forward_layer_state_with_vlm_inputs(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
        per_layer_inputs: Option<&MlxArray>,
        bidirectional_block_ids: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Gemma 4 forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        let n_layers = self.model.text_model.layers.len();
        if let Some(row) = rows.iter().position(|row| row.len() != n_layers) {
            return Err(format!(
                "Gemma 4 forward: row {row} holds {} layers of state, the model has {n_layers}",
                rows[row].len()
            ));
        }
        let selected = request.row_selection(rows.len())?;
        // A decode-graph step (issue #3668) runs a single row's plain decode
        // token through the batched forward below: its RoPE offsets, write
        // slots and page tables are then staged arrays, where the single-row
        // forward hands them over as host values.
        let graph_step_row = mlxcel_core::step_graph::structure_active()
            && shape[1] == 1
            && request.mask.is_none()
            && request.input_embeddings.is_none()
            && request.last_pos.is_none()
            && per_layer_inputs.is_none()
            && bidirectional_block_ids.is_none();
        if let [state] = rows
            && !graph_step_row
        {
            return Ok(self.forward_layer_state_row(
                request.input_ids,
                &request.with_last_pos(selected.for_row(0)),
                state,
                per_layer_inputs,
                bidirectional_block_ids,
            ));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some()
                || per_layer_inputs.is_some()
                || bidirectional_block_ids.is_some()
            {
                return Err("Gemma 4 forward: a multi-row batch takes token ids only".to_string());
            }
            // A cold, unmasked cohort (equal-length prompts with no adopted
            // prefix) runs as one `[B, L]` forward: every dense op sees
            // `B * L` rows and only the cache write splits by row.
            // A right-padded cohort needs no mask (the pads follow every real
            // token and the scheduler rewinds them); each row is then sampled
            // at its own last real position.
            if shape[1] != 1
                && request.mask.is_none()
                && let Some(mut layers) = batched::CohortLayer::transpose(rows)
            {
                return Ok(self.model.forward_cohort_with_caches(
                    request.input_ids,
                    &mut layers,
                    selected,
                ));
            }
            let mut result: Option<UniquePtr<MlxArray>> = None;
            for (row_idx, state) in rows.iter_mut().enumerate() {
                let input = mlxcel_core::slice(
                    request.input_ids,
                    &[row_idx as i32, 0],
                    &[row_idx as i32 + 1, shape[1]],
                );
                // A stacked cohort mask is `[B, L, L]`: the row takes its own.
                // Any other mask broadcasts to every row.
                let row_mask = request
                    .mask
                    .filter(|mask| {
                        matches!(mlxcel_core::array_shape(mask)[..], [b, _, _] if b == shape[0])
                    })
                    .map(|mask| mlxcel_core::batched_decode::row_mask(mask, row_idx, shape[1]));
                let row_request = request
                    .with_last_pos(selected.for_row(row_idx))
                    .with_mask(row_mask.as_deref().or(request.mask));
                let logits = self.forward_layer_state_row(&input, &row_request, state, None, None);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Gemma 4 forward: empty batch".to_string());
        }

        Ok(self
            .model
            .forward_batched_decode_with_caches(request.input_ids, rows))
    }

    /// Row-wise exact verify (31B and 12B) is validated only
    /// for B=1 linear verify.
    /// Used by: MTP scheduler dispatch and direct tree-target capability checks.
    pub fn mtp_requires_linear_singleton(&self) -> bool {
        self.model.config.mtp_requires_linear_singleton()
    }

    /// Whether MTP may engage on this loaded checkpoint at `block_size`,
    /// measured rather than predicted.
    ///
    /// The Gemma 4 arms of `mtp_capable_target` used to return `true`
    /// unconditionally, which advertised temperature-0 byte-identity the
    /// hardware does not always provide: on Apple GPU generation 15+ MLX
    /// dispatches `M >= 2` affine-quantized matmuls to `qmv_wide`, whose
    /// K-reduction order differs from the single-token `qmv`, and the
    /// measured result is a systematic token divergence, not f16 jitter
    /// (issue #1188). This routes through the same
    /// [`mtp_exactness_gate`] the Qwen 3.5 family uses: probe once per
    /// process at the configured block width, on failure retry with
    /// `qmv_wide` disabled and keep it off when that restores exactness
    /// (measured ~23% on this family's verify forward, #1188), and decline
    /// to classic decode when neither arm is exact unless
    /// `MLXCEL_MTP_ALLOW_INEXACT` is set.
    ///
    /// Used by: `mtp_capable_target` (server burst dispatch) and the
    /// offline CLI MTP gate in `commands::generate`.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        let key = ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Gemma4,
            block_size: block_size as u32,
            hidden_size: self.model.config.hidden_size as u32,
            num_hidden_layers: self.model.config.num_hidden_layers as u32,
        };
        mtp_exactness_gate(key, || self.probe_block_chain_exactness(block_size))
    }

    /// Measure whether a `T = block_size` verify block produces
    /// byte-identical logits to `block_size` single-token decode steps on
    /// this checkpoint.
    ///
    /// Mirrors `Qwen35Model::probe_block_chain_exactness`; the comparison,
    /// the multi-draw rationale, and the failure policy live in
    /// [`crate::models::speculative_exactness`]. Runs on throwaway caches
    /// built directly from the inner model, so neither the wrapper's
    /// fallback `internal` slot nor any scheduler-owned `seq_id` slot is
    /// touched — the constraint that kept the Gemma 4 arms on an
    /// unconditional `true` before this existed.
    ///
    /// Both arms project full-width logits through the tied LM head
    /// (`forward_with_caches_and_embeddings`), so the probe covers the
    /// `M = K` versus `M = 1` dispatch of the head projection as well as
    /// the decoder layers, exactly as the Qwen probe does.
    pub fn probe_block_chain_exactness(&self, block_size: usize) -> BlockChainExactness {
        let lengths = self.model.config.mtp_probe_prompt_lengths();
        self.probe_block_chain_exactness_at(block_size, &lengths)
    }

    /// [`Self::probe_block_chain_exactness`] over draws of the given prompt
    /// lengths, one draw per entry.
    ///
    /// Used by: [`Self::probe_block_chain_exactness`] and the exactness survey test.
    pub fn probe_block_chain_exactness_at(
        &self,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        let verdict = self.probe_block_chain_exactness_impl(block_size, prompt_lengths, false);
        if verdict.is_equal() || matches!(verdict, BlockChainExactness::NotRun(_)) {
            return verdict;
        }
        // Capture only a failed startup probe, never a serving forward. The
        // ordinary probe remains unsynchronized between sub-operations.
        let localized = self.probe_block_chain_exactness_impl(block_size, prompt_lengths, true);
        if matches!(localized, BlockChainExactness::Localized { .. }) {
            localized
        } else {
            verdict
        }
    }

    fn probe_block_chain_exactness_impl(
        &self,
        block_size: usize,
        prompt_lengths: &[usize],
        trace: bool,
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = self.model.config.vocab_size;
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }

        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let position_bytes = |logits: &UniquePtr<MlxArray>, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let row = mlxcel_core::slice(logits, &[0, index, 0], &[shape[0], index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&row)
        };

        // The short draws catch projection dispatch changes. One draw past
        // the standard sliding window also tests real buffered verify keys;
        // a short-only pass does not establish long-context parity (#1983).
        for (draw, prompt_len) in prompt_lengths.iter().copied().enumerate() {
            // Synthetic ids, varied per draw: dispatch depends only on shape
            // and `M`, but whether a last-ulp kernel difference lands on a
            // differing byte depends on the values (see the false-pass note
            // in `models::speculative_exactness`).
            let salt = draw * 977 + 1;
            let wrap = |i: usize, stride: usize, offset: usize| {
                ((i * stride + offset + salt) % vocab) as i32
            };
            let prompt: Vec<i32> = (0..prompt_len).map(|i| wrap(i, 7, 1)).collect();
            let block: Vec<i32> = (0..block_size).map(|i| wrap(i, 13, 3)).collect();

            // Chain arm: prefill, then one token at a time — the shape
            // classic decode runs, and the contract's reference.
            let mut chain_caches = self.make_configured_caches();
            let _ = self.model.forward_with_caches_and_embeddings(
                &as_input(&prompt),
                None,
                &mut chain_caches,
                None,
                None,
            );
            let mut chain_positions: Vec<Vec<u8>> = Vec::with_capacity(block_size);
            let mut chain_trace = Vec::with_capacity(block_size);
            for token in &block {
                let mut run = || {
                    let mut sinks = Gemma4SpeculativeSinks {
                        capture_probe: trace,
                        ..Default::default()
                    };
                    let out = self.model.forward_with_caches_and_speculative_sinks(
                        &as_input(&[*token]),
                        None,
                        &mut chain_caches,
                        None,
                        None,
                        None,
                        Some(&mut sinks),
                        None,
                        None,
                    );
                    probe_trace::capture(
                        self.model.config.num_hidden_layers,
                        "final",
                        "LM head",
                        &out,
                    );
                    out
                };
                let (out, stages) = if trace {
                    probe_trace::with_capture(run)
                } else {
                    (run(), Vec::new())
                };
                chain_positions.push(position_bytes(&out, 0));
                chain_trace.push(stages);
            }

            // Block arm: fresh caches, same prefill, the whole block at once.
            let mut block_caches = self.make_configured_caches();
            let _ = self.model.forward_with_caches_and_embeddings(
                &as_input(&prompt),
                None,
                &mut block_caches,
                None,
                None,
            );
            for cache in block_caches
                .iter_mut()
                .filter(|_| self.mtp_requires_linear_singleton())
            {
                if cache
                    .enable_mtp_rotating_buffer(super::gemma4_mtp_target::mtp_rotating_buffer_size(
                        block_size,
                    ))
                    .is_err()
                {
                    return BlockChainExactness::NotRun("rotating verify buffer unavailable");
                }
            }
            let mut run = || {
                let mut sinks = Gemma4SpeculativeSinks {
                    mtp_verify: true,
                    capture_probe: trace,
                    ..Default::default()
                };
                let out = self.model.forward_with_caches_and_speculative_sinks(
                    &as_input(&block),
                    None,
                    &mut block_caches,
                    None,
                    None,
                    None,
                    Some(&mut sinks),
                    None,
                    None,
                );
                probe_trace::capture(
                    self.model.config.num_hidden_layers,
                    "final",
                    "LM head",
                    &out,
                );
                out
            };
            let (out, block_trace) = if trace {
                probe_trace::with_capture(run)
            } else {
                (run(), Vec::new())
            };
            let block_positions: Vec<Vec<u8>> = (0..block_size)
                .map(|i| position_bytes(&out, i as i32))
                .collect();

            let verdict = compare_block_against_chain(&block_positions, &chain_positions);
            if !verdict.is_equal() {
                if trace
                    && let Some(location) =
                        probe_trace::first_divergence(&block_trace, &chain_trace)
                {
                    return BlockChainExactness::Localized {
                        verdict: Box::new(verdict),
                        location,
                    };
                }
                return verdict;
            }
        }
        BlockChainExactness::Equal
    }

    pub(crate) fn input_embeddings(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.model.text_model.embed_tokens.forward(input_ids)
    }

    pub(crate) fn get_per_layer_inputs(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        if self.model.config.hidden_size_per_layer_input == 0 {
            None
        } else {
            Some(self.model.text_model.get_per_layer_inputs(input_ids))
        }
    }

    /// Id-less embeddings forward that projects only the `last_pos` hidden
    /// row through the LM head, for prefill callers that sample a single
    /// position. No bidirectional overlay.
    ///
    /// Used by: the three `forward_last_logits*` overrides on this wrapper.
    pub(crate) fn last_logits_with_inputs_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_layer_state(None, |sequence_caches| {
            self.model.forward_last_with_caches_and_embeddings(
                input_ids,
                input_embeddings,
                sequence_caches,
                mask,
                per_layer_inputs,
                last_pos,
            )
        })
    }

    /// [`Self::forward_unified_with_inputs_and_sequence_id`] variant that
    /// projects only the `last_pos` hidden row through the LM head.
    ///
    /// Used by: [`crate::vision::Gemma4UnifiedModel`] and
    /// [`crate::vision::Gemma4VLModel`] embeddings prefill.
    pub(crate) fn unified_last_logits_with_inputs_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        bidirectional_block_ids: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_layer_state(None, |sequence_caches| {
            self.model.forward_unified_last_with_caches_and_embeddings(
                input_ids,
                input_embeddings,
                sequence_caches,
                mask,
                per_layer_inputs,
                bidirectional_block_ids,
                last_pos,
            )
        })
    }

    /// Gemma 4 / Gemma 4 Unified VLM-prefill / step fallback forward (id-less CLI /
    /// single-row tests). Scheduler sequences reach
    /// [`Self::forward_layer_state_with_vlm_inputs`].
    ///
    /// Used by: [`crate::vision::Gemma4UnifiedModel::forward_with_embeddings_and_sequence_id`],
    /// [`crate::vision::Gemma4VLModel::forward_with_embeddings_and_sequence_id`].
    pub(crate) fn forward_unified_with_inputs_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        bidirectional_block_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_layer_state(None, |sequence_caches| {
            self.model.forward_unified_with_caches_and_embeddings(
                input_ids,
                input_embeddings,
                sequence_caches,
                mask,
                per_layer_inputs,
                bidirectional_block_ids,
            )
        })
    }

    /// Read-only access to the wrapped text config (for the Gemma 4 Unified
    /// runtime to inspect `use_bidirectional_attention`, `sliding_window`,
    /// etc. without re-parsing the checkpoint).
    pub(crate) fn text_config(&self) -> &TextConfig {
        &self.model.config
    }

    pub(crate) fn num_layers_value(&self) -> usize {
        self.model.text_model.layers.len()
    }

    /// Sliding-window size of the sliding-attention layers.
    ///
    /// Used by the ragged batched MTP target adapter to gate variable-length
    /// prefill eligibility: ragged left-padded prefill is only admitted when
    /// `max_prompt_len <= sliding_window` (the non-capped RotatingKVCache
    /// regime), where the windowed left-padding mask is well-defined.
    pub(crate) fn sliding_window_value(&self) -> usize {
        self.model.config.sliding_window
    }

    pub(crate) fn eos_token_ids_value(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    /// Read the current absolute KV-cache offset for the requested
    /// attention-layer family in `state` (or the id-less fallback slot when
    /// `None`).
    ///
    /// Used by: `Gemma4MtpTargetAdapter` to rebind the assistant drafter
    /// with the same post-rollback absolute offset that upstream exposes
    /// as `prompt_cache[0].offset`.
    pub(crate) fn speculative_cache_offset(
        &self,
        state: Option<&mut [LayerState]>,
        layer_type: &str,
    ) -> i32 {
        self.with_layer_state(state, |sequence_caches| {
            first_cache_offset(sequence_caches, layer_type)
        })
    }

    /// Enable buffered rotating caches for a Gemma 4 MTP B=1 target slot.
    ///
    /// Mirrors upstream mlx-vlm's `BufferedRotatingKVCache` conversion after
    /// prompt prefill: full-attention and KV-shared layers are left unchanged,
    /// while sliding-attention caches keep a small temporary prefix buffer so
    /// MTP verify bursts can be rolled back without destructive ring wrap.
    ///
    /// Used by: `Gemma4MtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn enable_mtp_rotating_cache_buffer(
        &self,
        state: Option<&mut [LayerState]>,
        buffer_size: i32,
    ) {
        self.with_layer_state(state, |sequence_caches| {
            for layer in sequence_caches.iter_mut() {
                if let LayerState::Rotating(cache) = layer
                    && let Err(error) = cache.enable_speculative_buffer(buffer_size)
                {
                    tracing::warn!(
                        error,
                        buffer_size,
                        "Gemma4 MTP could not enable rotating-cache rollback buffer"
                    );
                }
            }
        });
    }

    /// Returns the text model's hidden size (embedding dimension).
    ///
    /// Used by: `Gemma4VLModel::get_input_embeddings_with_audio` to apply the
    /// `sqrt(hidden_size)` embed scale to text embeddings before merging in
    /// vision / audio features. Vision and audio features must NOT be scaled
    /// again since they are already in the language-model embedding space
    pub fn hidden_size(&self) -> usize {
        self.model.config.hidden_size
    }

    /// Sink-aware forward used by the Gemma 4 MTP target path.
    ///
    /// Runs against the caller-borrowed scheduler-owned `state` when `Some`,
    /// or the wrapper's id-less fallback slot when `None`.
    ///
    /// Used by: `Gemma4MtpTargetAdapter` and `MtpGenerator`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_speculative_sinks(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        state: Option<&mut [LayerState]>,
        capture_layer_ids: Option<&[usize]>,
        sinks: Option<&mut Gemma4SpeculativeSinks>,
        per_row_valid_end: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        self.with_layer_state(state, |sequence_caches| {
            self.model.forward_with_caches_and_speculative_sinks(
                input_ids,
                input_embeddings,
                sequence_caches,
                mask,
                per_layer_inputs,
                capture_layer_ids,
                sinks,
                None,
                per_row_valid_end,
            )
        })
    }

    /// Prefill one scheduler-sized chunk and project only its last row, exactly
    /// like classic serving, while retaining the final chunk's assistant seed.
    /// Used by: Gemma4MtpTargetAdapter for the corrected 31B and 12B geometries.
    pub(crate) fn prefill_mtp_chunk(
        &self,
        input_ids: &MlxArray,
        state: Option<&mut [LayerState]>,
        sinks: Option<&mut Gemma4SpeculativeSinks>,
    ) -> UniquePtr<MlxArray> {
        self.with_layer_state(state, |caches| {
            self.model
                .prefill_last_logits_with_sinks(input_ids, caches, sinks)
        })
    }

    /// [`Self::prefill_mtp_chunk`] against a caller-owned cache vector.
    /// Used by: `Gemma4MtpBatchedTargetAdapter` per-row prefill on the
    /// row-wise geometries (issue #2190).
    pub(crate) fn prefill_mtp_chunk_explicit_cache(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Cache],
        sinks: Option<&mut Gemma4SpeculativeSinks>,
    ) -> UniquePtr<MlxArray> {
        self.model
            .prefill_last_logits_with_sinks(input_ids, caches, sinks)
    }

    /// Turn on the row-wise MTP verify flags a production 31B (or Metal/CUDA 12B)
    /// geometry sets at load, so a tiny fixture exercises that path.
    #[cfg(test)]
    pub(crate) fn force_mtp_row_verify_for_test(&mut self) {
        for layer in &mut self.model.text_model.layers {
            layer.self_attn.mtp_row_verify = true;
            layer.self_attn.mtp_row_rope = true;
        }
    }

    /// Whether every speculative cache this wrapper builds is dense FP16, the
    /// only layout the batched MTP per-row prefill can stack (issue #2190).
    pub(crate) fn speculative_caches_are_dense_fp16(&self) -> bool {
        verify_rows::caches_are_dense_fp16(&self.make_configured_caches())
    }

    /// Whether the layers run MTP verify row by row, which is
    /// [`Self::mtp_requires_linear_singleton`] as the layers recorded it at
    /// load time. The batched MTP adapter keys its exact prefill and verify
    /// on this.
    pub(crate) fn mtp_row_verify_enabled(&self) -> bool {
        self.model.text_model.mtp_row_verify_enabled()
    }

    /// Sink-aware forward against a **caller-owned** `[B, ...]` cache
    /// vector (batched MTP dispatch).
    ///
    /// Unlike [`Self::forward_with_speculative_sinks`], this variant does
    /// NOT borrow scheduler-owned layer state. The batched MTP target adapter
    /// ([`crate::models::gemma4_mtp_target::Gemma4MtpBatchedTargetAdapter`])
    /// owns a single `Vec<Cache>` whose every per-layer cache carries a
    /// leading batch dim `B` and drives all `B` rows through one forward
    /// pass. The per-`SequenceId` slot model is single-row by
    /// construction (one `Vec<Cache>` per `SequenceId`), so it cannot
    /// express a `[B, ...]` verify forward — hence the explicit-cache
    /// entrypoint.
    ///
    /// Behaviourally identical to the seq-id variant once the cache is
    /// resolved: same masks, same sink capture, same per-layer-input
    /// projection.
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpBatchedTargetAdapter`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_speculative_sinks_explicit_cache(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        per_layer_inputs: Option<&MlxArray>,
        mask: Option<&MlxArray>,
        caches: &mut [Cache],
        capture_layer_ids: Option<&[usize]>,
        sinks: Option<&mut Gemma4SpeculativeSinks>,
        left_padding: Option<&[i32]>,
        per_row_valid_end: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        self.model.forward_with_caches_and_speculative_sinks(
            input_ids,
            input_embeddings,
            caches,
            mask,
            per_layer_inputs,
            capture_layer_ids,
            sinks,
            left_padding,
            per_row_valid_end,
        )
    }

    /// Sink-aware hidden forward used by Gemma 4 MTP deferred greedy
    /// verification.
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter`].
    /// KV length the next forward on `seq_id` will treat as history.
    ///
    /// The same value `forward_with_speculative_sinks` derives internally
    /// when it builds its own causal mask (`first_present_cache_offset`), so
    /// a caller that supplies a mask instead can size it to match. Anything
    /// else silently misaligns the mask against the cache.
    ///
    /// Exposed for draft-tree verification (issue #1204): a tree mask is
    /// `[nodes, offset + nodes]` and the caller has to know `offset` to build
    /// it. Reading the cache is preferable to threading the number down from
    /// the round loop, which would leave two sources for one fact.
    ///
    /// Used by: `Gemma4MtpTargetAdapter::verify_forward_tree`.
    pub(crate) fn sequence_kv_offset(&self, state: Option<&mut [LayerState]>) -> i32 {
        self.with_layer_state(state, |caches| first_present_cache_offset(caches))
    }

    /// Normalize a pre-norm hidden state before handing it to the MTP
    /// assistant drafter.
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter`].
    pub(crate) fn speculative_draft_hidden(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.model.speculative_draft_hidden(hidden)
    }

    /// Allocate a fresh per-layer cache vector for a batched MTP burst
    /// Every cache starts empty; the batched verify pass
    /// grows them with a leading batch dim `B` once the first `[B, L]`
    /// prefill flows through
    /// [`Self::forward_with_speculative_sinks_explicit_cache`].
    ///
    /// Distinct from the [`LanguageModel::make_caches`] trait method
    /// (which returns an empty `Vec<KVCache>` because Gemma 4 owns its
    /// caches internally) — this returns the heterogeneous
    /// `Vec<Cache>` (`KVCache | RotatingKVCache`) the speculative
    /// forward actually consumes.
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpBatchedTargetAdapter`].
    pub fn make_speculative_caches(&self) -> Vec<Cache> {
        self.make_configured_caches()
    }

    /// Rewind the per-sequence target KV caches after a Gemma 4 MTP
    /// speculative-decoding round. Mirrors the upstream Python
    /// hook
    /// (https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/language.py lines
    /// 608-646) bit-for-bit:
    ///
    /// 1. `n = max(accepted) + 1`, `trim = block_size - n`.
    /// 2. If `trim > 0`, each cache is trimmed by `trim` via
    ///    [`Cache::trim_speculative`] (dispatches to `KVCache::trim` for
    ///    full-attention caches and `RotatingKVCache::trim` for
    ///    sliding-attention caches).
    /// 3. For batched verify with at least one row having `accepted > 0`,
    ///    each rotating cache additionally gets per-row tail-zeroing via
    ///    [`Cache::zero_partial_accept_tail`] — required because rows with
    ///    different accept counts share the same KV buffer.
    ///
    /// The full-accept edge case (`accepted == block_size - 1` for every
    /// row, equivalent to `n == block_size`) results in `trim == 0` and no
    /// per-row zeroing (because every row's `start == kv_len`).
    ///
    /// Routes to the per-`SequenceId` cache slot (or the wrapper's internal
    /// fallback slot when `seq_id` is `None`) — same isolation pattern as
    /// the rest of `Gemma4Wrapper`.
    ///
    /// `gdn_states` is intentionally elided from the Rust signature: Gemma
    /// 4 has no SSM/GDN state, and the Python API-parity placeholder is
    /// unnecessary in the typed Rust API surface (the future hybrid-model
    /// MTP wrappers will define their own analogue).
    ///
    /// Returns `Ok(())` on success, or an `Err` describing the failure
    /// (e.g. mismatched batch shape between cache buffer and `accepted`,
    /// or rotating-cache write index that predates the verify pass).
    ///
    /// Used by: future `MtpGenerator` Gemma 4 verify loop.
    pub fn rollback_speculative_cache(
        &self,
        state: Option<&mut [LayerState]>,
        accepted: &[i32],
        block_size: i32,
    ) -> Result<(), String> {
        if accepted.is_empty() {
            return Err("rollback_speculative_cache: accepted slice must be non-empty".into());
        }
        if block_size <= 0 {
            return Err(format!(
                "rollback_speculative_cache: block_size must be positive (got {block_size})"
            ));
        }
        let max_a = *accepted.iter().max().unwrap();
        if max_a < 0 {
            return Err(format!(
                "rollback_speculative_cache: accepted values must be non-negative \
                 (got max = {max_a})"
            ));
        }
        if max_a > block_size - 1 {
            return Err(format!(
                "rollback_speculative_cache: max(accepted) ({max_a}) cannot exceed \
                 block_size - 1 ({})",
                block_size - 1
            ));
        }
        let n = max_a + 1;
        let trim = block_size - n;
        let is_batch = accepted.len() > 1;
        // valid_ends[i] = accepted[i] + 1
        let valid_ends: Vec<i32> = accepted.iter().map(|a| a + 1).collect();

        self.with_layer_state(state, |sequence_caches| -> Result<(), String> {
            for layer in sequence_caches.iter_mut() {
                if trim > 0 {
                    match layer {
                        LayerState::Kv(cache) => {
                            cache.trim(trim);
                        }
                        LayerState::Rotating(cache) => {
                            cache.trim(trim);
                        }
                        LayerState::PagedSliding(cache) => {
                            cache.rewind(trim)?;
                        }
                        LayerState::Empty => {}
                        other => {
                            return Err(format!(
                                "rollback_speculative_cache: unexpected {} layer",
                                other.storage_name()
                            ));
                        }
                    }
                }
                if is_batch
                    && max_a > 0
                    && let LayerState::Rotating(cache) = layer
                {
                    let mut tmp = Cache::Rotating(std::mem::replace(
                        cache,
                        RotatingKVCache::new(cache.max_size),
                    ));
                    let res = tmp.zero_partial_accept_tail(&valid_ends, block_size);
                    let Cache::Rotating(restored) = tmp else {
                        unreachable!()
                    };
                    *cache = restored;
                    res?;
                }
            }
            Ok(())
        })
    }

    /// Whether every cache of this sequence can roll back a scattered accept
    /// set right now.
    ///
    /// Asked **before** a tree is drafted, not after it is verified. The
    /// rotating sliding-window caches answer from their state, so the tree
    /// path is available per round rather than per model, and a round that
    /// appends a tree block it cannot roll back has no recovery: the linear
    /// rollback would keep the wrong entries rather than fail (issue #1204).
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter`].
    pub fn can_gather_speculative_cache(&self, state: Option<&mut [LayerState]>) -> bool {
        self.with_layer_state(state, |sequence_caches| {
            sequence_caches.iter().all(|layer| match layer {
                LayerState::Kv(cache) => cache.can_gather_within_tail(),
                LayerState::Rotating(cache) => cache.can_gather_within_tail(),
                LayerState::Empty => true,
                _ => false,
            })
        })
    }

    /// Keep only the verify block slots named by `kept`, on every cache of
    /// this sequence.
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpTargetAdapter`].
    pub fn gather_speculative_cache(
        &self,
        state: Option<&mut [LayerState]>,
        block_size: i32,
        kept: &[i32],
    ) -> Result<(), String> {
        if block_size <= 0 {
            return Err(format!(
                "gather_speculative_cache: block_size must be positive (got {block_size})"
            ));
        }
        self.with_layer_state(state, |sequence_caches| -> Result<(), String> {
            for layer in sequence_caches.iter_mut() {
                match layer {
                    LayerState::Kv(cache) => cache.gather_within_tail(block_size, kept)?,
                    LayerState::Rotating(cache) => cache.gather_within_tail(block_size, kept)?,
                    LayerState::Empty => {}
                    other => {
                        return Err(format!(
                            "gather_speculative_cache: unexpected {} layer",
                            other.storage_name()
                        ));
                    }
                }
            }
            Ok(())
        })
    }

    /// Per-row tail-zero rollback against a **caller-owned** `[B, ...]`
    /// cache vector (batched MTP dispatch).
    ///
    /// Identical trim + per-row tail-zero logic as
    /// [`Self::rollback_speculative_cache`], but operates on an explicit
    /// `&mut [Cache]` instead of resolving through the per-`SequenceId`
    /// slot. The batched MTP adapter owns its `[B, ...]` caches directly,
    /// so it bypasses the pool's per-sequence layer state.
    ///
    /// `accepted` is the per-row accept slice from the batched
    /// speculative walk (length `B`). The global trim amount is
    /// `block_size - (max(accepted) + 1)`; rows whose accept count is
    /// below `max(accepted)` get their KV tail per-row zeroed via
    /// [`Cache::zero_partial_accept_tail`].
    ///
    /// Used by: [`crate::models::gemma4_mtp_target::Gemma4MtpBatchedTargetAdapter`].
    pub fn rollback_speculative_cache_explicit(
        &self,
        caches: &mut [Cache],
        accepted: &[i32],
        block_size: i32,
    ) -> Result<(), String> {
        if accepted.is_empty() {
            return Err(
                "rollback_speculative_cache_explicit: accepted slice must be non-empty".into(),
            );
        }
        if block_size <= 0 {
            return Err(format!(
                "rollback_speculative_cache_explicit: block_size must be positive \
                 (got {block_size})"
            ));
        }
        let max_a = *accepted.iter().max().unwrap();
        if max_a < 0 {
            return Err(format!(
                "rollback_speculative_cache_explicit: accepted values must be non-negative \
                 (got max = {max_a})"
            ));
        }
        if max_a > block_size - 1 {
            return Err(format!(
                "rollback_speculative_cache_explicit: max(accepted) ({max_a}) cannot exceed \
                 block_size - 1 ({})",
                block_size - 1
            ));
        }
        let n = max_a + 1;
        let trim = block_size - n;
        let is_batch = accepted.len() > 1;
        let valid_ends: Vec<i32> = accepted.iter().map(|a| a + 1).collect();

        for cache in caches.iter_mut() {
            if trim > 0 {
                cache.trim_speculative(trim);
            }
            if is_batch && max_a > 0 {
                cache.zero_partial_accept_tail(&valid_ends, block_size)?;
            }
        }
        Ok(())
    }

    /// Issue #203: divergent-round batched MTP rollback. Replaces the
    /// global-max trim + tail-zero contract of
    /// [`Self::rollback_speculative_cache_explicit`] with per-row compaction:
    /// each row's accepted verify-window K/V moves down to the row's logical
    /// valid end (`ve_pre[r]`), restoring the contiguous-prefix layout
    /// (physical slot == logical position) the per-row RoPE rotation and the
    /// divergent verify mask assume. The cache offset is then trimmed to
    /// `o_post = max(ve_pre[r] + accepted[r] + 1)`, which this returns.
    ///
    /// Called by the batched MTP adapter only when at least one row's
    /// `ve_pre[r]` lags the shared physical write base (`o_pre`); uniform
    /// rounds keep using `rollback_speculative_cache_explicit`, whose
    /// behaviour this exactly reduces to when `ve_pre[r] == o_pre` for all
    /// rows.
    pub fn rollback_speculative_cache_divergent(
        &self,
        caches: &mut [Cache],
        ve_pre: &[i32],
        accepted: &[i32],
        block_size: i32,
    ) -> Result<i32, String> {
        if accepted.is_empty() || ve_pre.len() != accepted.len() {
            return Err(format!(
                "rollback_speculative_cache_divergent: ve_pre rows ({}) and accepted rows \
                 ({}) must match and be non-empty",
                ve_pre.len(),
                accepted.len()
            ));
        }
        if block_size <= 0 {
            return Err(format!(
                "rollback_speculative_cache_divergent: block_size must be positive \
                 (got {block_size})"
            ));
        }
        let max_a = *accepted.iter().max().unwrap();
        if accepted.iter().any(|&a| a < 0) {
            return Err(
                "rollback_speculative_cache_divergent: accepted values must be non-negative".into(),
            );
        }
        if max_a > block_size - 1 {
            return Err(format!(
                "rollback_speculative_cache_divergent: max(accepted) ({max_a}) cannot \
                 exceed block_size - 1 ({})",
                block_size - 1
            ));
        }
        let o_post = ve_pre
            .iter()
            .zip(accepted)
            .map(|(&v, &a)| v + a + 1)
            .max()
            .unwrap();
        for cache in caches.iter_mut() {
            cache.compact_partial_accept_rows(ve_pre, accepted, block_size)?;
            let n = cache.offset() - o_post;
            if n > 0 {
                cache.trim_speculative(n);
            }
        }
        Ok(o_post)
    }
}

impl LanguageModel for Gemma4Wrapper {
    fn batched_decode_kind(&self) -> mlxcel_core::generate::BatchedDecodeKind {
        mlxcel_core::generate::BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // No `seq_id` plumbed through (legacy CLI / single-row tests).
        // Route to the fallback `internal` slot.
        self.forward_with_sequence_id(input_ids, None, _caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            None,
            _caches,
            mask,
        )
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_layer_state(None, |sequence_caches| {
            self.model.forward_with_caches_and_embeddings(
                input_ids,
                None,
                sequence_caches,
                mask,
                None,
            )
        })
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match batch_caches.len() {
            0 => mlxcel_core::zeros(&[0, 1, 1], mlxcel_core::dtype::FLOAT32),
            1 => self.forward(input_ids, batch_caches[0], None),
            // Anonymous rows cannot select independent scheduler-owned state:
            // advance the single fallback slot serially.
            _ => forward_gemma4_rows(self, input_ids, None, batch_caches, None),
        }
    }

    /// Scheduler rows carry their state through `forward_layer_state`. A
    /// caller supplying sequence ids on the `KVCache`-slice entry bypassed
    /// the pool and is refused. Without ids the serial fallback forward stays.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    /// Prefill override: project only the last real position through the
    /// 262k-vocab LM head instead of materializing `[1, seq_len, vocab]`
    /// logits plus a `final_logit_softcapping` copy (issues #672, #1972).
    ///
    /// Applies at every prompt length. Before #1972 prompts up to 4096 tokens
    /// kept the full-logits path so the first token came from the batched
    /// head kernel; the single-row kernel computes the same `hidden[last] @ W`
    /// row, and greedy output was verified identical on E4B and 12B.
    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_last_logits_with_sequence_id(input_ids, None, _caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits_with_inputs_and_sequence_id(input_ids, None, None, mask, seq_id, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits_with_inputs_and_sequence_id(
            input_ids,
            input_embeddings,
            None,
            mask,
            seq_id,
            last_pos,
        )
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_layer_state(None, |sequence_caches| {
            self.model.forward_with_caches_and_embeddings(
                input_ids,
                input_embeddings,
                sequence_caches,
                mask,
                None,
            )
        })
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.input_embeddings(input_ids))
    }

    /// Hand out the target embedding table for Gemma 4 MTP assistants.
    ///
    /// The assistant drafter's own embedding width can differ from the
    /// target backbone width (for example 31B target 5376 vs assistant
    /// 1024). Binding the target table lets `draft_block` concatenate
    /// `[token_embed, target_hidden]` at `2 * backbone_hidden_size`,
    /// matching upstream Gemma 4 MTP.
    fn embed_tokens_module(&self) -> Option<mlxcel_core::layers::UnifiedEmbedding> {
        Some(self.model.text_model.embed_tokens.clone_shared())
    }

    /// Empty external caches: Gemma 4 is scheduler-owned and keeps its
    /// heterogeneous layer state in the pool's `LayerState` vector.
    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_caches();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Sliding layers hold a `RotatingKVCache`, which stores FP16 for every
    /// mode but an aligned `Turbo4Asym` (issue #2783). KV-shared layers carry
    /// `LayerStateKind::None` and report `None`. Derived from the same table
    /// the pool allocates from.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        let config = &self.model.text_model.config;
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| Self::layer_kind(config, layer_idx))
    }

    /// Full, sliding and KV-shared (`None`) layers from the model config
    /// (issue #3324). The default `sequence_state_layout()` reads this and
    /// answers scheduler-owned.
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        let config = &self.model.text_model.config;
        Some(
            (0..self.model.text_model.layers.len())
                .map(|layer_idx| Self::layer_kind(config, layer_idx))
                .collect(),
        )
    }

    /// Per-layer paged KV geometry from the config (issue #3664): sliding
    /// layers keep `sliding_window` tokens of `num_key_value_heads` x
    /// `head_dim`, full layers keep everything at their own head count and
    /// `global_head_dim`, and KV-shared layers store nothing. `shared_kv`
    /// stays false on the `attention_k_eq_v` full layers: only the raw
    /// projection is shared, while the cached K carries `k_norm` and partial
    /// RoPE and the cached V a scale-free `v_norm` (see `project_kv_tensors`).
    ///
    /// Sliding layers are marked outside the pool when this wrapper keeps them
    /// in dense ring caches (`MLXCEL_PAGED_SLIDING=0`, or a non-FP16 KV
    /// mode), so the planner reserves their window per sequence instead of
    /// sizing a pool slab for them.
    fn paged_layer_geometry(&self) -> Option<Vec<mlxcel_core::cache::PagedLayerGeometry>> {
        let paged_sliding = self.supports_paged_sliding_state();
        Some(
            Self::paged_geometry(
                &self.model.text_model.config,
                self.model.text_model.layers.len(),
            )
            .into_iter()
            .map(|layer| match layer.kind {
                mlxcel_core::cache::PagedLayerKind::Sliding { .. } if !paged_sliding => {
                    layer.outside_pool()
                }
                _ => layer,
            })
            .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(Self::build_layer_state(
            &self.model,
            &self.kv_cache_layer_modes,
        ))
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(GEMMA4_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        self.forward_layer_state_with_vlm_inputs(request, rows, None, None)
    }

    fn reset_runtime_state(&self) {
        // Used by: bare single-row runs outside an engine sequence. Reset the
        // fallback slot before each fresh CLI / benchmark generation.
        self.reset_caches();
    }

    /// Snapshots are taken, restored, truncated and checkpointed by the
    /// prompt cache's generic code over the sequence's layer state
    /// (`server::prompt_cache::state_snapshot`), under
    /// [`Self::layer_state_snapshot_spec`]. Only a quantized configuration
    /// uses them: an FP16 sequence lives in paged blocks and is reused as a
    /// paged prompt-cache entry (issue #3256).
    fn supports_snapshot_reuse(&self) -> bool {
        !self.supports_paged_sliding_state()
    }

    /// Every non-KV-shared layer FP16: full layers pool-backed, sliding layers
    /// window-bounded paged blocks, and KV-shared layers empty (issue #3256).
    fn supports_paged_sliding_state(&self) -> bool {
        self.paged_sliding
            && (0..self.model.text_model.layers.len()).all(|layer_idx| {
                self.model.text_model.config.is_kv_shared_layer(layer_idx)
                    || self.kv_cache_layer_modes.mode_for_layer(layer_idx) == KVCacheMode::Fp16
            })
    }

    fn num_layers(&self) -> usize {
        self.model.text_model.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.model.eos_token_ids.clone()
    }

    /// Gemma 4 supports native batched decode over scheduler-owned
    /// [`LayerState`] rows. Identified single-token rows share projections,
    /// norms, dense/MoE feed-forward work and the LM head across the batch;
    /// only cache append and attention reduction stay row-local.
    fn supports_batching(&self) -> bool {
        true
    }

    /// Cold cohorts run as one `[B, L]` forward over the rows' layer state
    /// (`CohortLayer`, Report Step 59); anything else in a cohort falls back
    /// to the row loop. Opt-in, see [`cohort_prefill_enabled`].
    fn supports_batched_prefill(&self) -> bool {
        cohort_prefill_enabled()
    }

    /// Cohorts of different prompt lengths right-pad to one length: the
    /// scheduler rewinds each row's pad positions out of its layer state
    /// (`LayerState::rewind_padded_prefill`), which the model-owned caches of
    /// #1335 could not do. Single-prompt tile padding stays off
    /// (`supports_padded_prefill` below).
    fn supports_padded_cohort_prefill(&self) -> bool {
        true
    }

    /// Right padding needs no mask: causal attention never lets a real
    /// position see a later pad. Read only where padding is allowed, which
    /// for Gemma 4 is the batched-prefill cohort.
    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        // Tried enabling NA tile-aligned padded prefill (both with explicit
        // mask and maskless-causal) for the per_layer_input-free variants
        // (26B-a4b, 31B) and measured no change vs the default bulk forward
        // (26B long prefill 1836 → 1832 tok/s, 31B 430 → 435 tok/s — all
        // within run-to-run noise). Gemma 4's attention mix (sliding window,
        // K=V for full-attention layers, proportional RoPE) does not benefit
        // from the tile-aligned path in the same way plain causal models do,
        // so we keep the conservative default until a profiling-driven
        // rewrite of the prefill path.
        //
        // There is now a correctness reason to stay here too, so a future
        // profiling result must not flip this on its own: the scheduler trims
        // a padded chunk back out of the `CachePool`'s caches, and a
        // `model_owned` family has none there, so the pad positions would
        // stay in this model's own caches and push `offset` past the real
        // token count (issue #1335). Lifting it means implementing
        // `LanguageModel::trim_state` for both targets the way `Gemma3Wrapper`
        // does (issue #1755).
        false
    }
}

fn forward_gemma4_rows(
    model: &Gemma4Wrapper,
    input_ids: &MlxArray,
    seq_ids: Option<&[SequenceId]>,
    batch_caches: &mut [&mut [KVCache]],
    mask: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(input_ids);
    let row_len = shape.get(1).copied().unwrap_or(1);
    let first = mlxcel_core::slice(input_ids, &[0, 0], &[1, row_len]);
    let mut logits = model.forward_with_sequence_id(
        &first,
        seq_ids.and_then(|ids| ids.first().copied()),
        batch_caches[0],
        mask,
    );
    for (row, caches) in batch_caches.iter_mut().enumerate().skip(1) {
        let input = mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, row_len]);
        let row_logits = model.forward_with_sequence_id(
            &input,
            seq_ids.and_then(|ids| ids.get(row).copied()),
            caches,
            mask,
        );
        logits = mlxcel_core::concatenate(&logits, &row_logits, 0);
    }
    logits
}

#[cfg(test)]
mod gemma4_unified_mask_tests {
    use super::*;

    /// Read one f32 from a 2-D additive mask at `[q, k]`.
    fn mask_at(mask: &MlxArray, q: i32, k: i32) -> f32 {
        let scalar = mlxcel_core::slice(mask, &[q, k], &[q + 1, k + 1]);
        mlxcel_core::item_f32(&scalar)
    }

    #[test]
    fn overlay_opens_intra_block_bidirectionally() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // Sequence layout (block ids): text(-1) img(0) img(0) text(-1).
        // Base mask is plain causal [4, 4]; the overlay must additionally allow
        // the two image positions (1, 2) to attend to each other in BOTH
        // directions while leaving everything else causal.
        let base = create_causal_mask(4, 0);
        let block_ids = mlxcel_core::from_slice_i32(&[-1, 0, 0, -1], &[4]);
        let out = overlay_block_bidirectional(&base, &block_ids);
        mlxcel_core::eval(&out);

        let neg_inf_is = |v: f32| v.is_infinite() && v < 0.0;

        // Image position 1 may now attend forward to image position 2 (causal
        // would have masked this future key).
        assert_eq!(mask_at(&out, 1, 2), 0.0, "img1 must attend to img2");
        // And img2 -> img1 stays allowed (already causal).
        assert_eq!(mask_at(&out, 2, 1), 0.0, "img2 must attend to img1");
        // Self-attention within the block is allowed.
        assert_eq!(mask_at(&out, 1, 1), 0.0);

        // Text token 0 cannot attend forward to image token 1 (cross-block /
        // text→vision stays causal).
        assert!(
            neg_inf_is(mask_at(&out, 0, 1)),
            "text0 must NOT attend forward to img1",
        );
        // Text token 3 attends backward to images (causal) — unchanged.
        assert_eq!(mask_at(&out, 3, 1), 0.0);
        // Image token 1 cannot attend forward to text token 3.
        assert!(
            neg_inf_is(mask_at(&out, 1, 3)),
            "img1 must NOT attend forward to text3",
        );
    }

    #[test]
    fn windowed_overlay_keeps_the_block_inside_the_window() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let neg_inf_is = |v: f32| v.is_infinite() && v < 0.0;
        // Six image rows against a window of 3 (issue #4273): the unbounded
        // overlay reopens keys the window had closed; the windowed one opens
        // only keys ahead of the query.
        let base = mlxcel_core::utils::create_causal_mask_with_window_full(6, 0, Some(3));
        let block_ids = mlxcel_core::from_slice_i32(&[0; 6], &[6]);
        let unbounded = overlay_block_bidirectional(&base, &block_ids);
        let windowed = overlay_block_bidirectional_windowed(&base, &block_ids, Some(3));
        mlxcel_core::eval(&unbounded);
        mlxcel_core::eval(&windowed);
        assert_eq!(mask_at(&unbounded, 5, 0), 0.0);
        assert!(neg_inf_is(mask_at(&windowed, 5, 0)), "dist 5 >= window");
        assert!(neg_inf_is(mask_at(&windowed, 5, 2)), "dist 3 >= window");
        assert_eq!(mask_at(&windowed, 5, 3), 0.0);
        assert_eq!(mask_at(&windowed, 0, 5), 0.0, "keys ahead are unbounded");

        // Cached prefix (key axis wider than the query axis): the query rows
        // sit at the trailing columns, and prefix columns never match.
        let base = mlxcel_core::utils::create_causal_mask_with_window_full(3, 3, Some(2));
        let block_ids = mlxcel_core::from_slice_i32(&[0, 0, 0], &[3]);
        let windowed = overlay_block_bidirectional_windowed(&base, &block_ids, Some(2));
        mlxcel_core::eval(&windowed);
        assert_eq!(
            mask_at(&windowed, 0, 5),
            0.0,
            "row 0 (col 3) sees col 5 ahead"
        );
        assert!(neg_inf_is(mask_at(&windowed, 2, 3)), "dist 2 >= window");
        assert!(
            neg_inf_is(mask_at(&windowed, 2, 0)),
            "cached prefix stays closed"
        );
    }

    #[test]
    fn overlay_separate_blocks_do_not_cross_attend() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // text img(0) text img(1): the two images are in different blocks and
        // must NOT attend to each other bidirectionally.
        let base = create_causal_mask(4, 0);
        let block_ids = mlxcel_core::from_slice_i32(&[-1, 0, -1, 1], &[4]);
        let out = overlay_block_bidirectional(&base, &block_ids);
        mlxcel_core::eval(&out);

        // img at index 1 must NOT attend forward to img at index 3 (different
        // block) — stays causal (-inf).
        let v = mask_at(&out, 1, 3);
        assert!(
            v.is_infinite() && v < 0.0,
            "cross-block forward stays masked"
        );
        // Backward (3 -> 1) is allowed only by causality, not by same-block.
        assert_eq!(mask_at(&out, 3, 1), 0.0);
    }

    // [1, H, n, D] K/V tensor; only the key axis (n) matters here.
    fn make_kv(h: i32, n: i32, d: i32, base: f32) -> UniquePtr<MlxArray> {
        let count = (h * n * d) as usize;
        let data: Vec<f32> = (0..count).map(|i| base + i as f32).collect();
        mlxcel_core::from_slice_f32(&data, &[1, h, n, d])
    }

    /// Regression for #430: `first_cache_live_len` must return the
    /// full-attention `Cache::Standard` LIVE window (`live_len`), not the
    /// monotonic `offset`, so the prefill mask matches the K/V a continuation
    /// chunk's `update_and_fetch` returns after a `--max-kv-size` trim.
    #[test]
    fn first_cache_live_len_sizes_global_mask_from_live_window_after_trim() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const H: i32 = 2;
        const D: i32 = 4;
        let (n1, trimmed, m) = (8, 3, 4);
        let window = 6;

        // Layer 0 sliding (Rotating), layer 1 global (Standard): matches the
        // `first_cache_live_len` family lookups.
        let mut caches = vec![
            Cache::Rotating(RotatingKVCache::new(window)),
            Cache::Standard(KVCache::new()),
        ];
        if let Cache::Standard(ref mut c) = caches[1] {
            let _ = c.update_and_fetch(make_kv(H, n1, D, 0.0), make_kv(H, n1, D, 100.0));
            assert_eq!(c.trim_front(trimmed), trimmed);
        }

        let global_offset = first_cache_offset(&caches, "full_attention");
        let global_live_len = first_cache_live_len(&caches, "full_attention");
        assert_eq!(global_offset, n1, "first_cache_offset stays monotonic");
        assert_eq!(
            global_live_len,
            n1 - trimmed,
            "first_cache_live_len reports the trimmed live window"
        );
        assert!(global_live_len < global_offset);

        let (cont_k, _) = if let Cache::Standard(ref mut c) = caches[1] {
            c.update_and_fetch(make_kv(H, m, D, 200.0), make_kv(H, m, D, 300.0))
        } else {
            unreachable!()
        };
        let returned_klen = mlxcel_core::array_shape(&cont_k)[2];
        assert_eq!(returned_klen, global_live_len + m);

        let live_mask = create_causal_mask(m, global_live_len);
        mlxcel_core::eval(&live_mask);
        assert_eq!(
            *mlxcel_core::array_shape(&live_mask).last().unwrap(),
            returned_klen,
            "live_len-sized global mask must match the returned K/V"
        );
        let offset_mask = create_causal_mask(m, global_offset);
        mlxcel_core::eval(&offset_mask);
        assert!(
            *mlxcel_core::array_shape(&offset_mask).last().unwrap() > returned_klen,
            "offset-sized global mask must be wider than the returned K/V (the bug)"
        );
    }

    // Physical key-axis length of a rotating cache's buffer, which is what
    // `RotatingKVCache::seq_len()` reports outside buffered speculative mode.
    fn physical_len(cache: &RotatingKVCache) -> i32 {
        cache
            .keys
            .as_ref()
            .and_then(|k| k.as_ref())
            .map(|k| mlxcel_core::array_shape(k)[2])
            .expect("fixture cache must hold keys")
    }

    /// Regression for #1764: the sliding lookup of `first_cache_live_len`
    /// must size the prefill mask to the keys the next multi-token append
    /// returns.
    ///
    /// A prefill-only fixture cannot tell `seq_len()` from `visible_len()`,
    /// because `update_concat` stores exactly what it returns and leaves
    /// `physical == offset`. One decode step makes `update_in_place` grow the
    /// buffer by `step` slots ahead of `offset`, and only then does a mask
    /// sized from the physical length come out wider than the returned K/V.
    /// Mirrors the Gemma 3 guard from #1335
    /// (`live_len_matches_the_keys_a_multi_token_append_returns`).
    #[test]
    fn first_cache_live_len_sliding_matches_returned_keys() {
        const H: i32 = 2;
        const D: i32 = 4;
        const WINDOW: i32 = 512;
        let (prefill, appended) = (6, 3);

        let mut caches = vec![
            Cache::Rotating(RotatingKVCache::new(WINDOW)),
            Cache::Standard(KVCache::new()),
        ];
        let Cache::Rotating(ref mut rotating) = caches[0] else {
            unreachable!("layer 0 is constructed as Rotating")
        };

        // Turn one: a prefill, then one decode step.
        rotating.update_and_fetch(make_kv(H, prefill, D, 0.0), make_kv(H, prefill, D, 100.0));
        rotating.update_and_fetch(make_kv(H, 1, D, 50.0), make_kv(H, 1, D, 150.0));

        // Fixture guards. The two accessors disagree only while the buffer is
        // longer than `offset`, and `create_sliding_window_prefill_mask`
        // clamps the prior keys to `WINDOW - 1`, which would hide the
        // difference above that. A change to the growth policy should fail
        // here rather than let this test pass vacuously.
        let offset = rotating.offset;
        assert!(
            physical_len(rotating) > offset,
            "fixture must reach physical > offset; physical {}, offset {offset}",
            physical_len(rotating)
        );
        assert!(
            offset < WINDOW - 1,
            "fixture must stay below the window clamp; offset {offset}, window {WINDOW}"
        );

        // Turn two: the multi-token append. The forward sizes the mask from
        // the caches before the layer loop; the keys come out of the layer.
        let live_len = first_cache_live_len(&caches, "sliding_attention");
        let mask = create_sliding_window_prefill_mask(appended, live_len, WINDOW);
        let mask_keys = *mlxcel_core::array_shape(&mask)
            .last()
            .expect("mask must be rank >= 1");

        let Cache::Rotating(ref mut rotating) = caches[0] else {
            unreachable!("layer 0 is constructed as Rotating")
        };
        let (k, _) = rotating.update_and_fetch(
            make_kv(H, appended, D, 200.0),
            make_kv(H, appended, D, 300.0),
        );
        let returned = mlxcel_core::array_shape(&k)[2];

        assert_eq!(
            mask_keys, returned,
            "first_cache_live_len = {live_len} sized a sliding mask with {mask_keys} key columns, \
             but the append returned {returned} keys"
        );
    }

    /// Issue #1793: the turbo variant of
    /// [`first_cache_live_len_sliding_matches_returned_keys`]. With
    /// `--kv-cache-mode fp16+turbo4` the sliding layers hold a Turbo4Asym
    /// `RotatingKVCache`, whose multi-token append used to concatenate the
    /// whole physical buffer: after a decode step grew it, and after a
    /// speculative `trim` left rolled-back draft keys in it, the append
    /// returned more keys than the `visible_len()`-sized mask covers, and
    /// `trim_mask_to_keys` discarded the mask with a warning.
    #[test]
    fn first_cache_live_len_sliding_matches_returned_keys_turbo4() {
        const H: i32 = 2;
        // Turbo V quantization needs a head dim its rotation supports.
        const D: i32 = 64;
        const WINDOW: i32 = 512;

        let mut caches = vec![
            Cache::Rotating(RotatingKVCache::new_with_mode(
                WINDOW,
                mlxcel_core::cache::KVCacheMode::Turbo4Asym,
            )),
            Cache::Standard(KVCache::new()),
        ];
        let Cache::Rotating(ref mut rotating) = caches[0] else {
            unreachable!("layer 0 is constructed as Rotating")
        };
        // A prefill, one decode step (grows the buffer), then a draft block
        // that a rollback partly rejects.
        rotating.update_and_fetch(make_kv(H, 6, D, 0.0), make_kv(H, 6, D, 1.0));
        rotating.update_and_fetch(make_kv(H, 1, D, 2.0), make_kv(H, 1, D, 3.0));

        for (step, (appended, rollback)) in [(4, 3), (2, 0)].into_iter().enumerate() {
            let Cache::Rotating(ref rotating) = caches[0] else {
                unreachable!("layer 0 is constructed as Rotating")
            };
            assert!(
                physical_len(rotating) > rotating.offset,
                "step {step}: fixture must reach physical > offset; physical {}, offset {}",
                physical_len(rotating),
                rotating.offset
            );
            let live_len = first_cache_live_len(&caches, "sliding_attention");
            let mask = create_sliding_window_prefill_mask(appended, live_len, WINDOW);
            let mask_keys = *mlxcel_core::array_shape(&mask)
                .last()
                .expect("mask must be rank >= 1");
            let Cache::Rotating(ref mut rotating) = caches[0] else {
                unreachable!("layer 0 is constructed as Rotating")
            };
            let (k, _) = rotating
                .update_and_fetch(make_kv(H, appended, D, 4.0), make_kv(H, appended, D, 5.0));
            let returned = mlxcel_core::array_shape(&k)[2];
            assert_eq!(
                mask_keys, returned,
                "step {step}: first_cache_live_len = {live_len} sized a sliding mask with \
                 {mask_keys} key columns, but the turbo append returned {returned} keys"
            );
            if rollback > 0 {
                assert_eq!(rotating.trim(rollback), rollback);
            }
        }
    }

    /// Issue #2336: Gemma 4 with `--kv-cache-mode fp16+turbo4` aborted in SDPA
    /// (`Mask type must promote to output type float32`) once a prefill ran
    /// past the 1024-token sliding window.
    ///
    /// A Turbo4Asym cache stores and returns FP16 K/V whatever the model
    /// dtype, so a bf16 model hands SDPA a bf16 query with FP16 keys and
    /// values. MLX attends in `result_type(q, k, v)`, which is float32 for
    /// that pair (the CUDA overlay keeps fp16 + bf16 at float32). Inside the
    /// window Gemma 4 attends maskless, so nothing checked the mask. Past the
    /// window the sliding layers carry an additive band mask, and the bridge
    /// cast it to the query's bf16, which the CUDA promotion table does not
    /// widen to float32, so SDPA threw and the worker aborted.
    ///
    /// This drives the same pieces `Attention::attend` does on that path: a
    /// Turbo4Asym `RotatingKVCache` fed bf16 K/V, the past-window
    /// `create_sliding_window_prefill_mask`, `trim_mask_to_keys`, and
    /// `attention_from_ptr` with the layer window. It checks the output
    /// against the same attention computed entirely in float32. Before the fix
    /// the attention call aborts the test process with the error above.
    #[test]
    fn turbo4_past_window_sliding_mask_is_accepted_by_sdpa() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const HQ: i32 = 4;
        const H: i32 = 2;
        // Turbo V quantization needs a head dim its rotation supports.
        const D: i32 = 64;
        // Rotating turbo caches need a block-aligned window.
        const WINDOW: i32 = 64;
        const PREFILL: i32 = 48;
        const APPENDED: i32 = 32;

        fn bf16_tensor(h: i32, n: i32, d: i32, phase: f32) -> UniquePtr<MlxArray> {
            let count = (h * n * d) as usize;
            let data: Vec<f32> = (0..count)
                .map(|i| (i as f32 * 0.37 + phase).sin() * 0.5)
                .collect();
            let arr = mlxcel_core::from_slice_f32(&data, &[1, h, n, d]);
            mlxcel_core::astype(&arr, mlxcel_core::dtype::BFLOAT16)
        }

        let mut caches = vec![
            Cache::Rotating(RotatingKVCache::new_with_mode(
                WINDOW,
                mlxcel_core::cache::KVCacheMode::Turbo4Asym,
            )),
            Cache::Standard(KVCache::new()),
        ];
        let Cache::Rotating(ref mut rotating) = caches[0] else {
            unreachable!("layer 0 is constructed as Rotating")
        };
        rotating.update_and_fetch(
            bf16_tensor(H, PREFILL, D, 0.0),
            bf16_tensor(H, PREFILL, D, 1.0),
        );

        let live_len = first_cache_live_len(&caches, "sliding_attention");
        assert!(
            live_len + APPENDED > WINDOW,
            "fixture must run past the window; live {live_len} + {APPENDED} vs {WINDOW}"
        );
        let mask = create_sliding_window_prefill_mask(APPENDED, live_len, WINDOW);

        let Cache::Rotating(ref mut rotating) = caches[0] else {
            unreachable!("layer 0 is constructed as Rotating")
        };
        let (keys, values) = rotating.update_and_fetch(
            bf16_tensor(H, APPENDED, D, 2.0),
            bf16_tensor(H, APPENDED, D, 3.0),
        );
        let queries = bf16_tensor(HQ, APPENDED, D, 4.0);

        // Fixture guards: the dtype split is the whole bug.
        assert_eq!(
            mlxcel_core::array_dtype(&queries),
            mlxcel_core::dtype::BFLOAT16
        );
        assert_eq!(mlxcel_core::array_dtype(&keys), mlxcel_core::dtype::FLOAT16);
        assert_eq!(
            mlxcel_core::array_dtype(&values),
            mlxcel_core::dtype::FLOAT16
        );

        let local_mask = trim_mask_to_keys(Some(&mask), &keys, APPENDED)
            .expect("the past-window mask matches the returned keys and must be kept");
        let scale = 1.0 / (D as f32).sqrt();
        let attended = unsafe {
            mlxcel_core::layers::attention_from_ptr(
                &queries,
                &keys,
                &values,
                scale,
                local_mask.as_ref().unwrap() as *const MlxArray,
                0.0,
                WINDOW,
            )
        };
        let got = mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::astype(
            &attended,
            mlxcel_core::dtype::FLOAT32,
        ));

        let f32_of = |a: &MlxArray| mlxcel_core::astype(a, mlxcel_core::dtype::FLOAT32);
        let reference = unsafe {
            mlxcel_core::layers::attention_from_ptr(
                &f32_of(&queries),
                &f32_of(&keys),
                &f32_of(&values),
                scale,
                local_mask.as_ref().unwrap() as *const MlxArray,
                0.0,
                WINDOW,
            )
        };
        let want = mlxcel_core::utils::array_to_vec_f32(&reference);

        assert_eq!(got.len(), (HQ * APPENDED * D) as usize);
        assert_eq!(got.len(), want.len());
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            got.iter().all(|v| v.is_finite()),
            "past-window turbo4 attention produced a non-finite value"
        );
        assert!(
            max_diff < 1e-2,
            "past-window turbo4 attention diverged from the float32 reference by {max_diff}"
        );
    }

    /// Prompt-cache donation under `--kv-cache-mode fp16+turbo4` is decided by
    /// the mode, not by what the mode leaves in `keys` and `values`.
    /// `Turbo4Asym` keeps V in `v_packed`, so a populated cache holds keys and
    /// no values, and `snapshot_into` used to report "has only one of
    /// keys/values" because it checked the pairing before the mode (issue
    /// #2422). Since issue #3250 that state is donated, packed V included,
    /// for both cache kinds Gemma 4 holds; they go through the same
    /// `Cache::snapshot_into` call as `snapshot_sequence_state`. A mode that
    /// is still not carried is refused by name.
    #[test]
    fn turbo4_snapshot_donation_is_decided_by_the_mode() {
        use mlxcel_core::cache::KVCacheMode;
        const H: i32 = 2;
        const D: i32 = 64;
        const WINDOW: i32 = 64;
        const TOKENS: i32 = 16;

        fn bf16_tensor(phase: f32) -> UniquePtr<MlxArray> {
            let count = (H * TOKENS * D) as usize;
            let data: Vec<f32> = (0..count)
                .map(|i| (i as f32 * 0.37 + phase).sin() * 0.5)
                .collect();
            let arr = mlxcel_core::from_slice_f32(&data, &[1, H, TOKENS, D]);
            mlxcel_core::astype(&arr, mlxcel_core::dtype::BFLOAT16)
        }

        fn fill(cache: &mut Cache) {
            let _ = match cache {
                Cache::Rotating(cache) => {
                    cache.update_and_fetch(bf16_tensor(0.0), bf16_tensor(1.0))
                }
                Cache::Standard(cache) => {
                    cache.update_and_fetch(bf16_tensor(0.0), bf16_tensor(1.0))
                }
            };
        }

        let mut caches = [
            (
                "rotating",
                Cache::Rotating(RotatingKVCache::new_with_mode(
                    WINDOW,
                    KVCacheMode::Turbo4Asym,
                )),
            ),
            (
                "standard",
                Cache::Standard(KVCache::new_with_mode(KVCacheMode::Turbo4Asym)),
            ),
        ];
        for (idx, (kind, cache)) in caches.iter_mut().enumerate() {
            fill(cache);
            let prefix = format!("layer{idx}");
            let mut snapshot = ModelStateSnapshot::new("gemma4", TOKENS as usize);
            cache
                .snapshot_into(&mut snapshot, &prefix)
                .unwrap_or_else(|error| {
                    panic!("{prefix}: a Turbo4Asym {kind} cache is donated: {error}")
                });
            assert!(
                snapshot.tensor(&format!("{prefix}.{kind}.keys")).is_some()
                    && snapshot
                        .tensor(&format!("{prefix}.{kind}.v_packed"))
                        .is_some(),
                "{prefix}: the snapshot holds the keys and the packed values"
            );
            assert!(
                snapshot
                    .tensor(&format!("{prefix}.{kind}.values"))
                    .is_none(),
                "{prefix}: Turbo4Asym holds no FP16 values to store"
            );
        }

        for (mode, name) in [
            (KVCacheMode::Turbo4Delegated, "Turbo4Delegated"),
            (KVCacheMode::Turbo3Asym, "Turbo3Asym"),
        ] {
            let mut cache = Cache::Standard(KVCache::new_with_mode(mode));
            fill(&mut cache);
            let mut snapshot = ModelStateSnapshot::new("gemma4", TOKENS as usize);
            let error = cache
                .snapshot_into(&mut snapshot, "layer0")
                .expect_err("a mode a snapshot does not carry must not be donated");
            assert!(
                error.contains(name) && error.contains("not supported by model-state snapshots"),
                "{name}: the skip reason must name the mode, got: {error}"
            );
            assert!(
                !error.contains("only one of keys/values"),
                "{name}: misleading skip reason: {error}"
            );
            assert!(
                snapshot.is_empty(),
                "{name}: a refused snapshot stores nothing"
            );
        }

        // An empty Turbo4Asym layer (a KV-shared layer never populates its own
        // cache) still stores nothing and is not an error.
        let empty = Cache::Standard(KVCache::new_with_mode(KVCacheMode::Turbo4Asym));
        let mut snapshot = ModelStateSnapshot::new("gemma4", 0);
        empty
            .snapshot_into(&mut snapshot, "layer0")
            .expect("an empty quantized cache is skipped, not refused");
        assert!(snapshot.is_empty());
    }

    /// Issue #1764: what the pre-fix sliding lookup did to Gemma 4's masks.
    ///
    /// The lookup used to read `seq_len()`, so once the rotating buffer
    /// outgrew `offset` the sliding prefill mask carried surplus leading key
    /// columns. Gemma 4 never crashed on it, because `attend` passes every
    /// mask through `trim_mask_to_keys`, which keeps the trailing key columns.
    /// The open question was whether that crop put the window band in the
    /// right place.
    ///
    /// It did. The band depends only on `k - q - kept_prior`, so dropping the
    /// leading surplus columns of a mask built for a larger `kept_prior`
    /// leaves the mask for the smaller one. This test checks that value for
    /// value against a band built from logical positions, for both ways Gemma
    /// 4 reaches `physical > offset` (a decode step; a truncated snapshot
    /// restore or speculative rollback, where `trim` rewinds `offset` and
    /// keeps the buffer) and for an append inside the window as well as one
    /// whose later rows lose their oldest keys to it.
    #[test]
    fn pre_fix_sliding_mask_right_crop_is_the_visible_band() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const H: i32 = 1;
        const D: i32 = 2;
        const WINDOW: i32 = 16;

        // offset 5, physical 16: `update_in_place` grew the 4-slot prefill
        // buffer to the window.
        fn decoded() -> RotatingKVCache {
            let mut cache = RotatingKVCache::new(WINDOW);
            cache.update_and_fetch(make_kv(H, 4, D, 0.0), make_kv(H, 4, D, 100.0));
            cache.update_and_fetch(make_kv(H, 1, D, 50.0), make_kv(H, 1, D, 150.0));
            cache
        }
        // offset 6, physical 10: `trim` rewound offset and kept the buffer.
        fn truncated() -> RotatingKVCache {
            let mut cache = RotatingKVCache::new(WINDOW);
            cache.update_and_fetch(make_kv(H, 10, D, 0.0), make_kv(H, 10, D, 100.0));
            assert_eq!(cache.trim(4), 4, "fixture trim must drop 4 tokens");
            cache
        }

        // Additive band over the returned keys, from logical positions. With
        // `offset < WINDOW - 1` the append keeps every prior key, so column
        // `c` holds logical position `c`, and row `q` sits at `offset + q`.
        let reference = |appended: i32, offset: i32| -> Vec<f32> {
            let keys = offset + appended;
            (0..appended)
                .flat_map(|q| {
                    let pos = offset + q;
                    (0..keys).map(move |c| {
                        if c <= pos && c > pos - WINDOW {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect()
        };

        let fixtures: [(&str, fn() -> RotatingKVCache); 2] =
            [("decoded", decoded), ("truncated", truncated)];
        for (reach, build) in fixtures {
            // 3 stays inside the window; 14 pushes the last rows past it.
            for appended in [3, 14] {
                let mut cache = build();
                let offset = cache.offset;
                assert!(
                    physical_len(&cache) > offset && offset < WINDOW - 1,
                    "{reach}: fixture must reach physical > offset below the window clamp; \
                     physical {}, offset {offset}",
                    physical_len(&cache)
                );

                let pre_fix = create_sliding_window_prefill_mask(appended, cache.seq_len(), WINDOW);
                let fixed =
                    create_sliding_window_prefill_mask(appended, cache.visible_len(), WINDOW);
                let pre_fix_keys = *mlxcel_core::array_shape(&pre_fix).last().unwrap();
                let fixed_keys = *mlxcel_core::array_shape(&fixed).last().unwrap();

                let (keys, _) = cache.update_and_fetch(
                    make_kv(H, appended, D, 200.0),
                    make_kv(H, appended, D, 300.0),
                );
                let returned = mlxcel_core::array_shape(&keys)[2];
                assert_eq!(
                    returned,
                    offset + appended,
                    "{reach}/{appended}: every prior key kept"
                );
                assert_eq!(
                    fixed_keys, returned,
                    "{reach}/{appended}: fixed mask fits the keys"
                );
                assert!(
                    pre_fix_keys > returned,
                    "{reach}/{appended}: the pre-fix mask must be wider ({pre_fix_keys} vs {returned})"
                );

                let expected = reference(appended, offset);
                for (arm, mask) in [("pre-fix crop", &pre_fix), ("fixed", &fixed)] {
                    let attended = trim_mask_to_keys(Some(mask), &keys, appended)
                        .expect("a mask at least as wide as the keys is cropped, not discarded");
                    let values = mlxcel_core::utils::array_to_vec_f32(&attended);
                    assert_eq!(
                        values.len(),
                        expected.len(),
                        "{reach}/{appended}: {arm} mask has the wrong shape"
                    );
                    if let Some(at) = values.iter().zip(&expected).position(|(a, b)| a != b) {
                        let (q, c) = (at as i32 / returned, at as i32 % returned);
                        panic!(
                            "{reach}/{appended}: {arm} mask disagrees with the logical band at \
                             row {q}, key {c}: {} vs {}",
                            values[at], expected[at]
                        );
                    }
                }
            }
        }
    }

    /// Issue #885 sliding-family regression. During a chunked-prefill
    /// continuation the sliding `RotatingKVCache` is rolled over and returns
    /// `min(sliding_live_len, window - 1) + l` keys. The mask the fix builds
    /// from the live window (`create_sliding_window_prefill_mask`) must have a
    /// key axis EQUAL to those returned keys so `trim_mask_to_keys` keeps it,
    /// whereas the server's offset-0 chunk-local `create_padded_prefill_mask`
    /// is SHORTER than the returned keys (the discard-and-corrupt case). This
    /// is the deterministic proxy for chunked-vs-unchunked output parity: the
    /// divergence was entirely in this mask's key axis.
    #[test]
    fn chunked_continuation_sliding_mask_matches_returned_keys() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const H: i32 = 2;
        const D: i32 = 4;
        let window = 4;
        let m = 3; // continuation chunk length (l > 1)

        let mut cache = RotatingKVCache::new(window);
        // First chunk fills the window so the rotating cache is in the rolled-
        // over continuation state a chunked prefill reaches after chunk 0.
        cache.update_and_fetch(make_kv(H, window, D, 0.0), make_kv(H, window, D, 100.0));

        // The pre-continuation live window, exactly what the forward reads via
        // `first_cache_live_len` before the layer loop updates the cache.
        let sliding_live_len = cache.visible_len();

        // Continuation chunk: the rotating cache returns `window - 1` retained
        // prior keys plus all `m` new keys.
        let (k, _) = cache.update_and_fetch(make_kv(H, m, D, 200.0), make_kv(H, m, D, 300.0));
        let returned_klen = mlxcel_core::array_shape(&k)[2];

        // The fix: the sliding mask built from the live window matches the keys.
        let fixed = create_sliding_window_prefill_mask(m, sliding_live_len, window);
        mlxcel_core::eval(&fixed);
        assert_eq!(
            *mlxcel_core::array_shape(&fixed).last().unwrap(),
            returned_klen,
            "live-window sliding mask key axis must equal the rotating cache's returned keys"
        );

        // The bug: the server's offset-0 chunk-local mask is shorter than the
        // returned keys, so `trim_mask_to_keys` would discard it.
        let caller = mlxcel_core::utils::create_padded_prefill_mask(m, m, 0);
        mlxcel_core::eval(&caller);
        assert!(
            *mlxcel_core::array_shape(&caller).last().unwrap() < returned_klen,
            "offset-0 caller mask must be shorter than the returned keys (the discard case)"
        );

        // The correctly-sized mask survives `trim_mask_to_keys` (no discard).
        assert!(
            trim_mask_to_keys(Some(&fixed), &k, m).is_some(),
            "the live-window sliding mask must survive trim_mask_to_keys"
        );
    }

    /// Issue #885 full-attention-family companion. The chunked continuation's
    /// offset-0 caller mask is ALSO shorter than the full-attention `KVCache`'s
    /// returned keys (`global_live_len + l`), so the full-attention layers were
    /// silently discarding it too. The mask the fix builds
    /// (`create_causal_mask(l, global_live_len)`) matches the returned keys.
    #[test]
    fn chunked_continuation_global_mask_matches_returned_keys() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const H: i32 = 2;
        const D: i32 = 4;
        let n1 = 4; // first chunk
        let m = 3; // continuation chunk (l > 1)

        let mut cache = KVCache::new();
        cache.update_and_fetch(make_kv(H, n1, D, 0.0), make_kv(H, n1, D, 100.0));
        let global_live_len = cache.live_len();

        let (k, _) = cache.update_and_fetch(make_kv(H, m, D, 200.0), make_kv(H, m, D, 300.0));
        let returned_klen = mlxcel_core::array_shape(&k)[2];
        assert_eq!(returned_klen, global_live_len + m);

        let fixed = create_causal_mask(m, global_live_len);
        mlxcel_core::eval(&fixed);
        assert_eq!(
            *mlxcel_core::array_shape(&fixed).last().unwrap(),
            returned_klen,
            "live-window global mask key axis must equal the full-attention returned keys"
        );

        let caller = mlxcel_core::utils::create_padded_prefill_mask(m, m, 0);
        mlxcel_core::eval(&caller);
        assert!(
            *mlxcel_core::array_shape(&caller).last().unwrap() < returned_klen,
            "offset-0 caller mask must be shorter than the full-attention returned keys"
        );
        assert!(trim_mask_to_keys(Some(&fixed), &k, m).is_some());
    }

    /// Below the window the caller mask is returned untouched.
    ///
    /// This is what keeps the fix scoped: every context that fits inside the
    /// sliding window takes exactly the path it took before, so no existing
    /// caller-mask path changes behavior (issue #1204).
    #[test]
    fn sliding_mask_from_caller_is_identity_below_the_window() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mask = create_causal_mask(4, 8); // [4, 12]
        let out = sliding_mask_from_caller(&mask, 4, 8, 64);
        mlxcel_core::eval(&out);
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(&out, &mask, 0.0, 0.0)),
            "a context inside the window must not be re-masked"
        );
    }

    /// Past the window, a caller mask that lets a sliding layer see its whole
    /// history gets the band added.
    ///
    /// This is the draft-tree shape: `DraftTree::additive_mask_with_history`
    /// fills every history column with 0.0, so without this the sliding layers
    /// attend outside their window and a linear-tree verify stops matching the
    /// chain path it is defined to reproduce.
    #[test]
    fn sliding_mask_from_caller_adds_the_band_past_the_window() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const L: i32 = 4;
        const WINDOW: i32 = 8;
        const LIVE: i32 = 16;
        // All-attend over history + a causal block, the tree mask's shape.
        let all_attend = mlxcel_core::zeros(&[L, LIVE + L], mlxcel_core::dtype::FLOAT32);
        let out = sliding_mask_from_caller(&all_attend, L, LIVE, WINDOW);
        mlxcel_core::eval(&out);

        let band = create_sliding_window_prefill_mask(L, LIVE, WINDOW);
        mlxcel_core::eval(&band);
        assert_eq!(
            mlxcel_core::array_shape(&out),
            mlxcel_core::array_shape(&band),
            "the result must be sized to what the rotating cache returns"
        );
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(&out, &band, 0.0, 0.0)),
            "an all-attend caller mask past the window must reduce to the band"
        );
    }

    /// Past the window, a caller mask that already carries the band is
    /// unchanged by intersecting it again.
    ///
    /// The property every existing caller relies on: the batched and
    /// adopted-prefix prefill paths build window-aware masks, so applying the
    /// band a second time has to be a no-op rather than a tightening.
    #[test]
    fn sliding_mask_from_caller_leaves_an_already_banded_mask_alone() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const L: i32 = 4;
        const WINDOW: i32 = 8;
        const LIVE: i32 = 16;
        let banded = create_sliding_window_prefill_mask(L, LIVE, WINDOW);
        let out = sliding_mask_from_caller(&banded, L, LIVE, WINDOW);
        mlxcel_core::eval(&out);
        assert!(
            mlxcel_core::item_bool(&mlxcel_core::allclose(&out, &banded, 0.0, 0.0)),
            "intersecting a banded mask with its own band must change nothing"
        );
    }

    /// A mask LONGER than the keys (correctly-offset caller mask on the sliding
    /// family) must still be cropped, not discarded: the pre-#885 crop path is
    /// preserved for `query_len > 1`.
    #[test]
    fn trim_mask_to_keys_crops_when_mask_longer_than_keys() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const H: i32 = 2;
        const D: i32 = 4;
        let keys = make_kv(H, 4, D, 0.0); // 4 returned keys
        let mask = create_causal_mask(3, 5); // [3, 8], longer than the keys
        let trimmed = trim_mask_to_keys(Some(&mask), &keys, 3)
            .expect("a mask longer than the keys must crop, not discard");
        mlxcel_core::eval(&trimmed);
        assert_eq!(
            *mlxcel_core::array_shape(&trimmed).last().unwrap(),
            4,
            "the crop keeps the trailing `key_len` columns"
        );
    }

    /// A too-short mask on a MULTI-token chunk is discarded (returns `None`),
    /// not a panic. The #885 chunked-prefill corruption is prevented upstream by
    /// the caller-mask-branch rebuild in `forward_with_speculative_sinks`, so the
    /// only too-short multi-token mask that reaches here is the buffered MTP
    /// `RotatingKVCache` verify path, where discarding and falling back to
    /// `causal_attention` is correct (panicking here was the #891 DoS).
    #[test]
    fn trim_mask_to_keys_discards_too_short_multi_token() {
        const H: i32 = 2;
        const D: i32 = 4;
        let keys = make_kv(H, 6, D, 0.0); // 6 returned keys
        let short = mlxcel_core::utils::create_padded_prefill_mask(3, 3, 0); // [3, 3]
        // query_len = 3 (> 1): a too-short mask is discarded, not a panic.
        assert!(
            trim_mask_to_keys(Some(&short), &keys, 3).is_none(),
            "a too-short mask on a multi-token chunk is discarded, not a panic"
        );
    }

    /// Uniform attention to identity-valued keys exposes the effective mask:
    /// output column k is nonzero exactly when key k is visible. Use the
    /// uncompacted chronological buffer past the sliding window, including
    /// future draft slots, and compare each row with the single-token chain.
    #[test]
    fn trimmed_verify_mask_matches_chain_over_buffered_keys() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        const WINDOW: i32 = 8;
        const LIVE: i32 = 11;
        const WIDTH: i32 = 4;
        const DIM: i32 = 16;
        let total = LIVE + WIDTH;
        let q = mlxcel_core::zeros(&[1, 1, WIDTH, DIM], mlxcel_core::dtype::FLOAT32);
        let k = mlxcel_core::zeros(&[1, 1, total, DIM], mlxcel_core::dtype::FLOAT32);
        let mut identity = vec![0.0f32; (total * DIM) as usize];
        for key in 0..total {
            identity[(key * DIM + key) as usize] = 1.0;
        }
        let v = mlxcel_core::from_slice_f32(&identity, &[1, 1, total, DIM]);
        let short = create_sliding_window_prefill_mask(WIDTH, LIVE, WINDOW);
        assert!(trim_mask_to_keys(Some(&short), &k, WIDTH).is_none());
        let block = mlxcel_core::causal_attention(&q, &k, &v, 1.0, 0.0, WINDOW);
        let full_mask =
            mlxcel_core::utils::create_causal_mask_with_window_full(WIDTH, LIVE, Some(WINDOW));
        let bytes = mlxcel_core::array_to_raw_bytes(&full_mask);
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for row in 0..WIDTH {
            let end = LIVE + row + 1;
            for key in 0..total {
                let visible = key < end && key >= end - WINDOW;
                assert_eq!(values[(row * total + key) as usize] == 0.0, visible);
            }
            let query = slice_axis(&q, 2, row, row + 1);
            let keys = slice_axis(&k, 2, 0, end);
            let vals = slice_axis(&v, 2, 0, end);
            let chain = mlxcel_core::causal_attention(&query, &keys, &vals, 1.0, 0.0, WINDOW);
            let block_row = slice_axis(&block, 2, row, row + 1);
            let diff = mlxcel_core::abs(&mlxcel_core::subtract(&block_row, &chain));
            let total_diff = mlxcel_core::sum_all(&diff);
            assert!(
                mlxcel_core::item_f32(&total_diff) < 1e-6,
                "verify row {row} must use the chain's causal and sliding-window mask"
            );
        }
    }

    /// A too-short mask on single-token DECODE (`query_len == 1`) is still
    /// discarded (returns `None`): the decode kernel derives its own mask, so
    /// this path stays safe and unchanged.
    #[test]
    fn trim_mask_to_keys_discards_too_short_single_token_decode() {
        const H: i32 = 2;
        const D: i32 = 4;
        let keys = make_kv(H, 6, D, 0.0);
        let short = mlxcel_core::utils::create_padded_prefill_mask(1, 1, 0); // [1, 1]
        assert!(
            trim_mask_to_keys(Some(&short), &keys, 1).is_none(),
            "single-token decode still discards an undersized caller mask"
        );
    }

    // The Gemma 4 over-window (`sliding_prefill_mask_over_window_*`) and
    // within-window prefill-mask tests were hoisted to the shared
    // `mlxcel_core::utils::create_sliding_window_prefill_mask` tests in #410
    // (`sliding_window_prefill_mask_selects_full_when_fresh_over_window`,
    // `sliding_window_prefill_mask_within_window_matches_capped_builder`,
    // `full_windowed_mask_over_window_has_no_all_masked_row`). The Gemma 3
    // caller's no-trim invariant is additionally pinned in
    // `gemma3::gemma3_mask_tests`. Gemma 4's real-model over-window behaviour is
    // covered by the byte-identical regression on `gemma-4-12b-it-4bit`.
}

#[cfg(test)]
mod quant_scheme_tests {
    use super::{
        ModelArgs, QuantizationParams, dense_mlp_scaled_fused_path_eligible,
        dense_mlp_shared_quant_layout, per_layer_input_gate_fused_path_eligible,
        validate_quantization_scheme,
    };
    use mlxcel_core::dtype;
    use mlxcel_core::layers::QuantizedWeight;
    use mlxcel_core::{MlxArray, UniquePtr};
    use serde_json::json;

    /// Minimal quantized weight for guard-only tests: a small dummy
    /// weight/scale pair is enough since `per_layer_input_gate_fused_path_eligible`
    /// never touches the tensor payload, only the `global_scale` field.
    fn dummy_quantized_weight(global_scale: Option<UniquePtr<MlxArray>>) -> QuantizedWeight {
        QuantizedWeight {
            weight: mlxcel_core::ones(&[2, 2], dtype::FLOAT32),
            scales: mlxcel_core::ones(&[2, 2], dtype::FLOAT32),
            biases: None,
            group_size: 32,
            bits: 4,
            mode: "nvfp4".to_string(),
            global_scale,
            runtime_loras: Vec::new(),
        }
    }

    #[test]
    fn accepts_mlx_native_affine_quantization() {
        // MLX-native quant records only group_size/bits (no quant_method).
        let cfg = json!({ "quantization": { "group_size": 64, "bits": 4 } });
        assert!(validate_quantization_scheme(&cfg).is_ok());
    }

    #[test]
    fn accepts_absent_quantization() {
        // Non-quantized model: nothing to validate.
        let cfg = json!({ "model_type": "gemma4" });
        assert!(validate_quantization_scheme(&cfg).is_ok());
    }

    #[test]
    fn accepts_supported_block_float_mode() {
        let cfg = json!({ "quantization": { "group_size": 32, "bits": 4, "mode": "mxfp4" } });
        assert!(validate_quantization_scheme(&cfg).is_ok());
    }

    #[test]
    fn accepts_modelopt_nvfp4_repack_source() {
        let cfg = json!({
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {
                    "group_0": {
                        "weights": {
                            "dynamic": false,
                            "num_bits": 4,
                            "type": "float",
                            "group_size": 16
                        },
                        "targets": ["Linear"]
                    }
                }
            }
        });
        assert!(validate_quantization_scheme(&cfg).is_ok());
    }

    #[test]
    fn model_args_promotes_modelopt_nvfp4_quantization_config() {
        let args = ModelArgs {
            model_type: "gemma4".to_string(),
            text_config: json!({
                "model_type": "gemma4_text",
                "hidden_size": 5376,
                "num_hidden_layers": 1,
                "intermediate_size": 21504,
                "num_attention_heads": 32,
                "head_dim": 256,
                "rms_norm_eps": 1e-6,
                "vocab_size": 262144,
                "num_key_value_heads": 16,
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0 },
                    "full_attention": { "rope_theta": 1000000.0 }
                },
                "sliding_window": 1024,
                "max_position_embeddings": 262144,
                "layer_types": ["sliding_attention"]
            }),
            eos_token_id: None,
            quantization: None,
            quantization_config: Some(json!({
                "quant_method": "modelopt",
                "quant_algo": "NVFP4",
                "config_groups": {
                    "group_0": {
                        "weights": {
                            "dynamic": false,
                            "num_bits": 4,
                            "type": "float",
                            "group_size": 16
                        },
                        "targets": ["Linear"]
                    }
                }
            })),
        };

        let text = args.text_args();
        assert_eq!(text.group_size(), 16);
        assert_eq!(text.bits(), 4);
    }

    #[test]
    fn rejects_modelopt_without_nvfp4_repack_metadata() {
        for cfg in [
            json!({ "quantization_config": { "quant_method": "modelopt" } }),
            json!({
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "INT4",
                    "config_groups": {
                        "group_0": {
                            "weights": {
                                "num_bits": 4,
                                "type": "int",
                                "group_size": 128
                            }
                        }
                    }
                }
            }),
        ] {
            assert!(
                validate_quantization_scheme(&cfg).is_err(),
                "non-NVFP4 ModelOpt metadata must remain rejected: {cfg}"
            );
        }
    }

    #[test]
    fn rejects_optiq_quant_method_and_names_it() {
        // The issue #467 model: an OptiQ-tagged quantization must be rejected
        // with a message that names the offending scheme.
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "quant_method": "optiq" }
        });
        let err = validate_quantization_scheme(&cfg).expect_err("OptiQ must be rejected");
        assert!(
            err.to_lowercase().contains("optiq"),
            "message must name the scheme: {err}"
        );
        assert!(
            err.contains("Unsupported quantization scheme"),
            "actionable message: {err}"
        );
    }

    #[test]
    fn rejects_unknown_mode() {
        let cfg = json!({ "quantization": { "group_size": 64, "bits": 4, "mode": "optiq" } });
        assert!(validate_quantization_scheme(&cfg).is_err());
    }

    /// The `mode` list is no longer owned here: it delegates to
    /// `mlxcel_core::layers::validate_quantization_mode`, so this guard and the
    /// loaders cannot disagree about the same config (issue #973). Delegation
    /// also makes the comparison exact, which is stricter than the normalized
    /// one this used to apply: a mode is a string MLX parses byte-for-byte, so
    /// accepting a trimmed or case-folded spelling here would only mean storing
    /// and forwarding a value the kernel then throws on.
    #[test]
    fn mode_check_delegates_to_the_core_allowlist() {
        for mode in mlxcel_core::layers::SUPPORTED_QUANTIZATION_MODES {
            let cfg = json!({ "quantization": { "group_size": 64, "bits": 4, "mode": mode } });
            assert!(
                validate_quantization_scheme(&cfg).is_ok(),
                "MLX accepts {mode}, so this guard must too"
            );
        }

        // Exact comparison: whitespace, casing and an empty string are all
        // values MLX would throw on.
        for mode in ["Affine", "AFFINE", " mxfp4", "mxfp4 ", "", "  "] {
            let cfg = json!({ "quantization": { "group_size": 64, "bits": 4, "mode": mode } });
            let err = validate_quantization_scheme(&cfg)
                .expect_err("a spelling MLX cannot parse must be rejected");
            assert!(
                err.contains("Unsupported quantization scheme"),
                "actionable message: {err}"
            );
        }

        // `quant_method` is a separate, gemma4-shaped policy (issue #467) and
        // keeps its permissive normalization: it never reaches an MLX kernel.
        for method in ["AFFINE", " affine ", ""] {
            let cfg = json!({ "quantization": { "quant_method": method } });
            assert!(
                validate_quantization_scheme(&cfg).is_ok(),
                "quant_method {method:?} names an MLX-native scheme and must stay accepted"
            );
        }
    }

    #[test]
    fn rejects_awq_gptq_quant_method() {
        for method in ["awq", "gptq", "AWQ"] {
            let cfg = json!({ "quantization": { "quant_method": method } });
            assert!(
                validate_quantization_scheme(&cfg).is_err(),
                "external method {method} must be rejected"
            );
        }
    }

    #[test]
    fn detects_scheme_nested_under_text_config() {
        // VLM configs nest text quantization under text_config.
        let cfg = json!({
            "text_config": { "quantization": { "quant_method": "optiq" } }
        });
        assert!(validate_quantization_scheme(&cfg).is_err());
    }

    #[test]
    fn detects_hf_quantization_config_object() {
        // HF-style external formats use a `quantization_config` object.
        let cfg = json!({ "quantization_config": { "quant_method": "gptq", "bits": 4 } });
        assert!(validate_quantization_scheme(&cfg).is_err());
    }

    #[test]
    fn dense_mlp_shared_quant_layout_accepts_uniform_frontier_variant() {
        let q = QuantizationParams {
            group_size: 32,
            bits: 4,
        };
        assert!(
            dense_mlp_shared_quant_layout(q, "affine", q, "affine", q, "affine"),
            "uniform gs32 MLP variants can use the shared-layout fused helper"
        );
    }

    #[test]
    fn dense_mlp_shared_quant_layout_rejects_mixed_down8_frontier_variant() {
        let q4 = QuantizationParams {
            group_size: 64,
            bits: 4,
        };
        let down8 = QuantizationParams {
            group_size: 64,
            bits: 8,
        };
        assert!(
            !dense_mlp_shared_quant_layout(q4, "affine", q4, "affine", down8, "affine"),
            "mixed down-proj-8-bit variants must use projection-local forwards because \
             compiled_gelu_approx_mlp_forward accepts only one quant layout"
        );
    }

    /// `MLP::forward`'s dense-MLP scaled fused path (issue #698 follow-up)
    /// mirrors `per_layer_input_gate_fused_path_eligible`'s single-token +
    /// kill-switch gating: no sidecar is unaffected by either toggle, a
    /// sidecar-carrying MLP is eligible only for single-token decode with the
    /// fold enabled, and multi-token bypasses the fused path regardless of
    /// the kill switch.
    #[test]
    fn dense_mlp_scaled_fused_path_eligible_no_sidecar_always_false() {
        // `any_sidecar = false` means `MLP::forward` takes the separate
        // unscaled fused path instead, so this helper is never consulted for
        // that branch; it must still report `false` for every toggle
        // combination since the scaled-path call itself is guarded on
        // `any_sidecar` first.
        for fused_scale_enabled in [true, false] {
            for single_token in [true, false] {
                assert!(
                    !dense_mlp_scaled_fused_path_eligible(
                        false,
                        fused_scale_enabled,
                        single_token,
                        16,
                        4,
                        "nvfp4"
                    ),
                    "no sidecar must never route through the scaled fused path \
                     (fused_scale_enabled={fused_scale_enabled}, single_token={single_token})"
                );
            }
        }
    }

    #[test]
    fn dense_mlp_scaled_fused_path_eligible_sidecar_single_token_enabled() {
        assert!(
            dense_mlp_scaled_fused_path_eligible(true, true, true, 16, 4, "nvfp4"),
            "sidecar + single-token + fold enabled must take the scaled fused path"
        );
    }

    #[test]
    fn dense_mlp_scaled_fused_path_eligible_native_nvfp4_prefill_enabled() {
        assert!(
            dense_mlp_scaled_fused_path_eligible(true, true, false, 16, 4, "nvfp4"),
            "sidecar + native NVFP4 multi-token prefill must take the shape-specific scaled \
             fused path when the fold is enabled"
        );
    }

    #[test]
    fn dense_mlp_scaled_fused_path_eligible_unknown_prefill_layout_bypasses() {
        for (group_size, bits, mode) in [(64, 4, "affine"), (64, 8, "affine"), (32, 4, "mxfp4")] {
            assert!(
                !dense_mlp_scaled_fused_path_eligible(true, true, false, group_size, bits, mode),
                "sidecar + multi-token must bypass the scaled fused path for unknown layouts \
                 (group_size={group_size}, bits={bits}, mode={mode})"
            );
        }
    }

    #[test]
    fn dense_mlp_scaled_fused_path_eligible_sidecar_rejects_when_fold_disabled() {
        assert!(
            !dense_mlp_scaled_fused_path_eligible(true, false, true, 16, 4, "nvfp4"),
            "sidecar must fall back to op-at-a-time when the fold is disabled even for \
             single-token decode"
        );
        assert!(
            !dense_mlp_scaled_fused_path_eligible(true, false, false, 16, 4, "nvfp4"),
            "sidecar must fall back to op-at-a-time when the fold is disabled for native \
             NVFP4 prefill"
        );
    }

    /// A per-layer-input gate/projection pair with no native-NVFP4
    /// `global_scale` sidecar on either side is always eligible for the
    /// compiled `compiled_per_layer_input_gate` fused path, regardless of the
    /// fold toggle or the query length (the unscaled graph is unchanged by
    /// issue #698 and its single-token follow-up).
    #[test]
    fn per_layer_input_gate_fused_path_eligible_without_global_scale() {
        let gate_qw = dummy_quantized_weight(None);
        let proj_qw = dummy_quantized_weight(None);
        for fused_scale_enabled in [true, false] {
            for single_token in [true, false] {
                assert!(
                    per_layer_input_gate_fused_path_eligible(
                        &gate_qw,
                        &proj_qw,
                        fused_scale_enabled,
                        single_token
                    ),
                    "no global_scale on either projection must always take the compiled fused \
                     path (fused_scale_enabled={fused_scale_enabled}, single_token={single_token})"
                );
            }
        }
    }

    /// Issue #698: the fused `compiled_per_layer_input_gate` path now folds the
    /// native-NVFP4 `weight_scale_2` sidecar, so a gate carrying one is
    /// eligible when the fold is enabled AND the call is single-token decode.
    #[test]
    fn per_layer_input_gate_accepts_fused_path_when_gate_has_global_scale() {
        let gate_qw = dummy_quantized_weight(Some(mlxcel_core::ones(&[1], dtype::FLOAT32)));
        let proj_qw = dummy_quantized_weight(None);
        assert!(
            per_layer_input_gate_fused_path_eligible(&gate_qw, &proj_qw, true, true),
            "a gate global_scale sidecar must take the fused path for single-token decode when \
             the fold is enabled"
        );
    }

    /// Issue #698 kill switch: with the fold disabled
    /// (`MLXCEL_DISABLE_FUSED_GLOBAL_SCALE`), a sidecar-carrying pair must fall
    /// through to the op-at-a-time path, where `UnifiedLinear::forward` applies
    /// the scalar. Covers a sidecar on the gate, on the proj, and on both, for
    /// a single-token call (the fold's only otherwise-eligible shape).
    #[test]
    fn per_layer_input_gate_rejects_fused_path_when_fold_disabled() {
        let with = || dummy_quantized_weight(Some(mlxcel_core::ones(&[1], dtype::FLOAT32)));
        let without = || dummy_quantized_weight(None);
        for (gate_qw, proj_qw, label) in [
            (with(), without(), "gate-only sidecar"),
            (without(), with(), "proj-only sidecar"),
            (with(), with(), "both sidecars"),
        ] {
            assert!(
                !per_layer_input_gate_fused_path_eligible(&gate_qw, &proj_qw, false, true),
                "{label}: a sidecar-carrying pair must fall back to op-at-a-time when the fold \
                 is disabled"
            );
        }
    }

    /// Issue #698 follow-up: a sidecar-carrying pair must bypass the fused
    /// path for a multi-token (prefill) call regardless of the fold toggle.
    /// The C++ bridge falls back to an uncompiled eager fold for multi-token
    /// sidecar calls, which regressed 2048-token prefill throughput by 8.3%
    /// versus the compiled op-at-a-time activation the bypass below uses, so
    /// multi-token must never route into the fused path even with the fold
    /// enabled.
    #[test]
    fn per_layer_input_gate_rejects_fused_path_for_multi_token_regardless_of_fold() {
        let with = || dummy_quantized_weight(Some(mlxcel_core::ones(&[1], dtype::FLOAT32)));
        let without = || dummy_quantized_weight(None);
        for (gate_qw, proj_qw, label) in [
            (with(), without(), "gate-only sidecar"),
            (without(), with(), "proj-only sidecar"),
            (with(), with(), "both sidecars"),
        ] {
            for fused_scale_enabled in [true, false] {
                assert!(
                    !per_layer_input_gate_fused_path_eligible(
                        &gate_qw,
                        &proj_qw,
                        fused_scale_enabled,
                        false
                    ),
                    "{label}: multi-token must bypass the fused path even when the fold is \
                     enabled (fused_scale_enabled={fused_scale_enabled})"
                );
            }
        }
    }

    /// Issue #698 mixed case: only the projection side carries a sidecar. The
    /// pair is eligible for a single-token call when the fold is enabled (the
    /// fused path treats the absent gate scale as no multiply) and ineligible
    /// when the fold is disabled or the call is multi-token.
    #[test]
    fn per_layer_input_gate_mixed_proj_only_sidecar_follows_fold_toggle() {
        let gate_qw = dummy_quantized_weight(None);
        let proj_qw = dummy_quantized_weight(Some(mlxcel_core::ones(&[1], dtype::FLOAT32)));
        assert!(
            per_layer_input_gate_fused_path_eligible(&gate_qw, &proj_qw, true, true),
            "proj-only sidecar must take the fused path for single-token decode when the fold \
             is enabled"
        );
        assert!(
            !per_layer_input_gate_fused_path_eligible(&gate_qw, &proj_qw, false, true),
            "proj-only sidecar must fall back when the fold is disabled"
        );
        assert!(
            !per_layer_input_gate_fused_path_eligible(&gate_qw, &proj_qw, true, false),
            "proj-only sidecar must fall back for multi-token even when the fold is enabled"
        );
    }
}

/// Unit coverage for issue #691: `QuantizationArgs::quant_params_for` must
/// diagnose malformed per-module overrides (a non-object value, or a
/// `group_size` / `bits` field with the wrong type, a negative value, a zero
/// group size, or an unsupported bit width) while still resolving valid
/// overrides and root-only configs unchanged.
#[cfg(test)]
mod quant_override_diagnostics_tests {
    use super::{QuantizationArgs, QuantizationParams};
    use serde_json::json;
    use std::collections::HashMap;

    fn args_with_override(
        group_size: usize,
        bits: usize,
        key: &str,
        value: serde_json::Value,
    ) -> QuantizationArgs {
        let mut overrides = HashMap::new();
        overrides.insert(key.to_string(), value);
        QuantizationArgs {
            group_size,
            bits,
            overrides,
        }
    }

    #[test]
    fn valid_override_applies_both_fields() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "group_size": 32, "bits": 8 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
            QuantizationParams {
                group_size: 32,
                bits: 8
            }
        );
    }

    #[test]
    fn valid_partial_override_keeps_root_default_for_the_omitted_field() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.down_proj",
            json!({ "bits": 8 }),
        );
        let params = args.quant_params_for("language_model.model.layers.0.mlp.down_proj");
        assert_eq!(
            params.group_size, 64,
            "group_size absent from the override must retain the root default"
        );
        assert_eq!(params.bits, 8);
    }

    #[test]
    fn absent_override_returns_root_defaults_unchanged() {
        let args = QuantizationArgs {
            group_size: 64,
            bits: 4,
            overrides: HashMap::new(),
        };
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
            QuantizationParams {
                group_size: 64,
                bits: 4
            }
        );
    }

    #[test]
    fn non_object_override_value_falls_back_to_root_defaults() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!(4),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
            QuantizationParams {
                group_size: 64,
                bits: 4
            },
            "a scalar override value must diagnose and fall back to root defaults instead of \
             panicking or being silently misinterpreted"
        );
    }

    #[test]
    fn string_typed_bits_falls_back_to_root_bits_but_sibling_group_size_still_applies() {
        // Regression for issue #691: "bits": "4" (string) must not be
        // silently treated as if it were the integer 4.
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "group_size": 32, "bits": "4" }),
        );
        let params = args.quant_params_for("language_model.model.layers.0.mlp.gate_proj");
        assert_eq!(
            params.group_size, 32,
            "the well-formed group_size sibling must still apply"
        );
        assert_eq!(
            params.bits, 4,
            "a string-typed bits value must fall back to the root default, not parse as 4"
        );
    }

    #[test]
    fn negative_group_size_falls_back_to_root_default() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "group_size": -32 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj")
                .group_size,
            64
        );
    }

    #[test]
    fn zero_group_size_falls_back_to_root_default() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "group_size": 0 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj")
                .group_size,
            64
        );
    }

    #[test]
    fn unsupported_bit_width_falls_back_to_root_default() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "bits": 7 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj")
                .bits,
            4
        );
    }

    #[test]
    fn float_typed_group_size_falls_back_to_root_default() {
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_proj",
            json!({ "group_size": 32.5 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj")
                .group_size,
            64
        );
    }

    #[test]
    fn sibling_metadata_keys_are_not_mistaken_for_the_queried_module_override() {
        // `mode` / `quant_method` / `quant_algo` / `config_groups` legitimately
        // live alongside per-module overrides in the flattened `overrides` map
        // (see `validate_quantization_scheme`); their presence must never
        // affect resolution of an unrelated, well-formed per-module override.
        let mut overrides = HashMap::new();
        overrides.insert("mode".to_string(), json!("mxfp4"));
        overrides.insert(
            "language_model.model.layers.0.mlp.gate_proj".to_string(),
            json!({ "group_size": 32, "bits": 4 }),
        );
        let args = QuantizationArgs {
            group_size: 64,
            bits: 4,
            overrides,
        };
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
            QuantizationParams {
                group_size: 32,
                bits: 4
            }
        );
    }

    #[test]
    fn typo_prefix_never_matched_falls_back_to_root_defaults_for_the_real_prefix() {
        // A typo'd override key never collides with a differently-named real
        // prefix lookup; the queried (correctly spelled) module simply sees
        // no override and keeps the root defaults.
        let args = args_with_override(
            64,
            4,
            "language_model.model.layers.0.mlp.gate_prj",
            json!({ "group_size": 32, "bits": 8 }),
        );
        assert_eq!(
            args.quant_params_for("language_model.model.layers.0.mlp.gate_proj"),
            QuantizationParams {
                group_size: 64,
                bits: 4
            }
        );
    }
}

#[cfg(test)]
#[path = "gemma4_paged_sliding_tests.rs"]
mod gemma4_paged_sliding_tests;
#[cfg(test)]
#[path = "gemma4_stage_tests.rs"]
pub(crate) mod gemma4_stage_tests;
#[cfg(test)]
#[path = "gemma4_stage_width_tests.rs"]
mod gemma4_stage_width_tests;
#[cfg(test)]
#[path = "gemma4_moe_verify_tests.rs"]
mod moe_verify_tests;

#[cfg(test)]
#[path = "gemma4_fused_moe_nvfp4_tests.rs"]
mod fused_moe_nvfp4_tests;
