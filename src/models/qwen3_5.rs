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

//! Qwen3.5: Hybrid Transformer + GatedDeltaNet (Linear Attention) + MoE
//!
//! Key differences from Qwen3Next:
//! - GatedDeltaNet uses 4 separate projections (in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)
//!   instead of 2 combined (in_proj_qkvz, in_proj_ba)
//! - Config uses rope_parameters dict instead of flat rope_theta/partial_rotary_factor
//! - Weight sanitization handles MTP weights and norm weight shifting
//! - MoE variant (qwen3_5_moe) uses text_config indirection and gate_up_proj split
//!
//! Reuses from qwen3_next: Qwen3NextAttention, MLP, SparseMoeBlock, SwitchGLU, SwitchLinear
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py

use crate::distributed::pipeline::LayerFilter;
use crate::distributed::pipeline::StageExecutionOutput;
use crate::distributed::pipeline::partial_loading::{
    drop_experts_outside_stage, filter_weight_map,
};
use crate::models::gated_delta::{
    GATED_DELTA_SLOTS, GatedDeltaCache, GatedDeltaOptions, HybridLayerCache, QK_L2NORM_EPS,
    RMSNormGated, fresh_gated_delta_layer_state, gated_delta_into_layer_state,
    gated_delta_update_chain_parity_with_options, gated_delta_update_with_options, normalize_qk,
};
use crate::models::loop_boundary::LoopBoundary;
use crate::models::model_owned::KvCacheLayerModes;
use crate::models::qwen_mrope_state::MRopeState;
use crate::models::qwen3_5_mhc::MhcPair;
use crate::models::qwen3_next::{
    MLP, Quantization, Qwen3NextAttention, Qwen3NextCache, Qwen3NextConfig, SparseMoeBlock,
};
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain, mtp_exactness_gate,
};
use crate::models::speculative_exactness_draws as draws;
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, RowSelection, select_rows};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, silu};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

/// Prompt length the exactness probe prefills before comparing arms, unless
/// `MLXCEL_MTP_PROBE_PROMPT_LEN` overrides it.
///
/// Long enough that the attention layers hold a real KV prefix rather than the
/// empty-cache special case, short enough that the probe stays a fraction of a
/// second on a 27B target.
///
/// Issue #1935 swept this over 8, 32, 64, 128, 256 and 512 on
/// `qwen3.5-4b-4bit`, looking for a length at which the probe would notice the
/// divergence a served burst has at verify widths 2 and 4. There is none: the
/// verdict is byte-identity at every length. What the probe misses is not a
/// short prefix but its own shape, one block immediately after a clean
/// prefill, and on that checkpoint the difference does not begin until several
/// dozen tokens past the prompt (position 194 at a 158-token prompt, 326 at a
/// 256-token one, in both cases whatever the accept pattern). The knob is kept
/// because that sweep is worth being able to repeat; the default is unchanged.
/// Since #2191 the CUDA probe prefills [`CUDA_PROBE_PROMPT_LEN`] tokens and adds
/// a long draw ([`PROBE_LONG_WALK`] tokens past the prompt) that does catch it.
///
/// See `docs/benchmark_results/versions/v0.8.0.md#dflash-width-2-4-residual-qwen35-gb10-2026-09-21`.
const DEFAULT_PROBE_PROMPT_LEN: usize = 8;

/// The probe's prompt length for this process.
///
/// `MLXCEL_MTP_PROBE_PROMPT_LEN` moves it without a rebuild, which is what the
/// #1935 record's length sweep uses and what an operator whose checkpoint makes
/// the default prefill too slow at startup can reach for. Values below 2 are
/// ignored: the probe needs a prefix to attend to.
fn probe_prompt_len() -> usize {
    static RESOLVED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RESOLVED.get_or_init(|| {
        std::env::var("MLXCEL_MTP_PROBE_PROMPT_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 2)
            .unwrap_or(DEFAULT_PROBE_PROMPT_LEN)
    })
}

/// Independent synthetic inputs the exactness probe compares before it
/// is allowed to report equality.
///
/// One is not enough. A kernel pair can differ by a byte or two out of
/// ten thousand, and at that amplitude whether any byte differs depends
/// on the draw, so a single input can report equality for arms that are
/// on different kernels. Three, because the failure the extra draws
/// guard against is a false *pass*, and each one costs about a second on
/// a 27B target at worker startup.
const PROBE_DRAWS: usize = 3;

/// Tokens past the prompt the CUDA-only long draw walks blocks and the chain
/// over. On `qwen3.5-4b-4bit` with the #2191 fix reverted the first differing
/// row of a served transcript sits 133 tokens past its prompt, and a
/// synthetic walk has to be long enough that a rare per-element rounding
/// difference reaches a byte with near certainty.
const PROBE_LONG_WALK: usize = 128;

/// Prompt length every CUDA probe draw prefills, short draws and the long
/// one, unless `MLXCEL_MTP_PROBE_PROMPT_LEN` asks for more. Close to the
/// 158-token prompt the hazard was measured at, and the cheapest
/// configuration measured in MLX CUDA graph-cache misses: each KV length the
/// probe visits can capture new graph topologies, and those misses count
/// toward the fatal lifetime limit #818 guards against, so the short draws
/// and the walk share one length range instead of adding a second one at
/// 8 tokens (#2191).
const CUDA_PROBE_PROMPT_LEN: usize = 160;

/// [`probe_prompt_len`] raised to [`CUDA_PROBE_PROMPT_LEN`] on CUDA.
/// Metal keeps its prompt length, and so its probe cost.
fn probe_prompt_len_for_host() -> usize {
    if mlxcel_core::cuda_is_available() {
        probe_prompt_len().max(CUDA_PROBE_PROMPT_LEN)
    } else {
        probe_prompt_len()
    }
}

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen35Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,

    // Linear attention parameters
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_key_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_value_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,

    // MoE parameters (0 = dense)
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_decoder_sparse_step")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // Rope parameters (dict format)
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    /// The training context. Read for one thing: the YaRN original context
    /// when `rope_parameters` declares `yarn` without
    /// `original_max_position_embeddings` (see [`Qwen35Config::yarn`]).
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,
    /// Per-layer `full_attention` / `linear_attention` kinds. When present it
    /// decides [`Qwen35Config::is_linear_layer`]; every published Qwen 3.5
    /// checkpoint spells a list that agrees with `full_attention_interval`,
    /// and a list that disagrees with a declared interval is refused
    /// ([`validate_layer_types_declaration`]).
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    pub vocab_size: usize,
    #[serde(default)]
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,

    /// Output-gate activation for the gated-delta (linear attention) layers.
    ///
    /// Originates in vLLM's `qwen_gdn_linear_attn.py`, which selects the gate
    /// from `{silu, swish, sigmoid}` and treats `swish` as an alias for
    /// `silu`. mlxcel hardcodes SiLU in `RMSNormGated::forward`
    /// (`src/models/gated_delta.rs`), so only the SiLU-equivalent spellings
    /// are implementable today. Absent in every Qwen3.5 checkpoint and
    /// `"swish"` in Qwen3.8-27B; both resolve to the hardcoded path.
    /// [`Qwen35Config::validate_supported`] rejects anything else instead of
    /// dropping the key and generating silently wrong output.
    #[serde(default)]
    pub output_gate_type: Option<String>,

    /// End-of-sequence token id(s) declared by the checkpoint. IndicOCR's
    /// Qwen3.5 fine-tune uses 262146 rather than the stock 248046/248044, so
    /// generation must read this instead of assuming the stock pair.
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

/// Config values a Qwen3.5-family checkpoint can declare that mlxcel has no
/// code path for.
///
/// Every variant here used to be a silently dropped key: `Qwen35Config` has
/// no `deny_unknown_fields`, so a checkpoint asking for behavior mlxcel does
/// not implement would load and then produce wrong output or a confusing
/// downstream failure. Each variant converts one of those into a named error
/// at load time.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Qwen35UnsupportedConfig {
    /// `text_config.output_gate_type` names an activation other than SiLU.
    #[error(
        "Qwen3.5-family config declares output_gate_type={0:?}, which mlxcel does not implement. \
         The gated-delta output gate is hardcoded to SiLU in RMSNormGated::forward, so only \
         \"silu\" and its alias \"swish\" (or an absent key) load correctly. Loading this \
         checkpoint would produce silently wrong output."
    )]
    OutputGateType(String),

    /// `text_config.rope_parameters.mrope_interleaved` is explicitly `false`.
    #[error(
        "Qwen3.5-family config declares rope_parameters.mrope_interleaved=false, which mlxcel \
         does not implement. The multimodal RoPE section is applied by InterleavedMRoPE \
         unconditionally (src/models/qwen3_next.rs), so a non-interleaved checkpoint would be \
         given interleaved positions and produce silently wrong output."
    )]
    MropeInterleavedDisabled,

    /// `text_config.rope_parameters.mrope_interleaved` is present but is not
    /// a JSON boolean (for example the string `"false"` or the number `0`).
    #[error(
        "Qwen3.5-family config declares rope_parameters.mrope_interleaved={0}, which is not a \
         JSON boolean. mlxcel treats a present-but-wrong-typed value as a load error instead of \
         silently treating it as absent: a checkpoint that means mrope_interleaved=false but \
         spells it as a string or a number would otherwise be given interleaved positions and \
         produce silently wrong output, exactly the failure mode MropeInterleavedDisabled exists \
         to catch."
    )]
    MropeInterleavedWrongType(String),

    /// Top-level `language_model_only` is present but is not a JSON boolean.
    #[error(
        "Qwen3.5-family config declares language_model_only={0}, which is not a JSON boolean. \
         mlxcel treats a present-but-wrong-typed value as a load error instead of silently \
         treating it as absent: a checkpoint that means language_model_only=true but spells it \
         as a string or a number would otherwise load through the vision path this flag exists \
         to opt out of."
    )]
    LanguageModelOnlyWrongType(String),

    /// `text_config.layer_types` is malformed: a value other than
    /// `full_attention` / `linear_attention`, a non-list, or a length other
    /// than `num_hidden_layers`.
    #[error(
        "Qwen3.5-family config declares text_config.layer_types {0}; every entry must be \
         \"full_attention\" or \"linear_attention\", one per hidden layer"
    )]
    LayerTypes(String),

    /// `text_config.layer_types` and `full_attention_interval` are both
    /// declared and name different full-attention layers.
    #[error(
        "Qwen3.5-family config declares full_attention_interval={interval} and layer_types={layer_types}, \
         which name different full-attention layers; mlxcel refuses to guess which one the \
         checkpoint was trained with"
    )]
    LayerTypesDisagree {
        interval: usize,
        layer_types: String,
    },
}

/// Cap an untrusted config value's textual representation before it is
/// embedded in an error message.
///
/// `config.json` is attacker- or mistake-controlled input. Without a cap, one
/// oversized value turns a single failed load into an oversized error: a
/// 1,002,990-byte `output_gate_type` string reproduced as 1,000,568 bytes of
/// process output before this existed.
///
/// Used by: the Qwen 3.5 config checks here and the SenseNova-Loop config
/// errors in `models::sensenova_loop`.
pub(crate) fn truncate_for_error(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let truncated: String = text.chars().take(max_chars).collect();
        format!("{truncated}...")
    }
}

/// Maximum length of a config value echoed back into an
/// [`Qwen35UnsupportedConfig`] error message. Long enough to show the
/// offending value; short enough that a hostile or malformed config cannot
/// inflate load-time error output.
pub(crate) const MAX_ERROR_VALUE_CHARS: usize = 64;

/// Reject VLM wrapper-config values that the Qwen3.5 VLM loader cannot honour.
///
/// `full_config` is the whole `config.json`, not `text_config`:
/// `language_model_only` lives at the top level next to `vision_config`.
/// Only the VLM loader calls this. `language_model_only: true` is accepted
/// (detection sends such configs to the text loader, #1367); only a
/// non-boolean value is refused.
///
/// A present-but-wrong-typed value (the JSON string `"true"`, the number `1`,
/// an object, ...) is rejected rather than read as absent via `.as_bool()`:
/// on a release binary, `language_model_only: "true"`, `1`, and `{}` all used
/// to pass this check and load.
pub fn validate_qwen35_wrapper_config(
    full_config: &serde_json::Value,
) -> Result<(), Qwen35UnsupportedConfig> {
    if let Some(value) = full_config.get("language_model_only") {
        match value.as_bool() {
            // `true` is a supported vision-stripped build (#1367): detection
            // routes it to the text loader, so it is not an error here.
            Some(true | false) => {}
            None => {
                return Err(Qwen35UnsupportedConfig::LanguageModelOnlyWrongType(
                    truncate_for_error(&value.to_string(), MAX_ERROR_VALUE_CHARS),
                ));
            }
        }
    }
    if let Some(text) = full_config.get("text_config") {
        validate_layer_types_declaration(text)?;
    }
    Ok(())
}

/// Refuse a malformed `layer_types` list, or one that disagrees with a
/// `full_attention_interval` the same config declares.
///
/// Reads the raw JSON because the parsed [`Qwen35Config`] fills an absent
/// interval with its default and so cannot tell "declared" from "defaulted".
///
/// Used by: [`validate_qwen35_wrapper_config`] (the Qwen 3.5 and SenseNova
/// VLM loaders) and the text loader in `Qwen35Model::load_impl`.
pub fn validate_layer_types_declaration(
    text_config: &serde_json::Value,
) -> Result<(), Qwen35UnsupportedConfig> {
    let Some(layer_types) = text_config.get("layer_types") else {
        return Ok(());
    };
    let shown = || truncate_for_error(&layer_types.to_string(), MAX_ERROR_VALUE_CHARS);
    let Some(types) = layer_types.as_array() else {
        return Err(Qwen35UnsupportedConfig::LayerTypes(shown()));
    };
    let mut is_full = Vec::with_capacity(types.len());
    for kind in types {
        match kind.as_str() {
            Some("full_attention") => is_full.push(true),
            Some("linear_attention") => is_full.push(false),
            _ => return Err(Qwen35UnsupportedConfig::LayerTypes(shown())),
        }
    }
    if let Some(layers) = text_config
        .get("num_hidden_layers")
        .and_then(serde_json::Value::as_u64)
        && layers as usize != types.len()
    {
        return Err(Qwen35UnsupportedConfig::LayerTypes(format!(
            "with {} entries for num_hidden_layers={layers}",
            types.len()
        )));
    }
    if let Some(interval) = text_config
        .get("full_attention_interval")
        .and_then(serde_json::Value::as_u64)
        .filter(|interval| *interval > 0)
    {
        let interval = interval as usize;
        let agrees = is_full
            .iter()
            .enumerate()
            .all(|(i, full)| *full == (i + 1).is_multiple_of(interval));
        if !agrees {
            return Err(Qwen35UnsupportedConfig::LayerTypesDisagree {
                interval,
                layer_types: shown(),
            });
        }
    }
    Ok(())
}

/// Where the MRoPE `position_ids` for one forward pass come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MRopePositionSource {
    /// Reuse the stored `[3, batch, total_len]` tensor by slicing the
    /// half-open window `[start, end)` off its last axis.
    SliceStored { start: i32, end: i32 },
    /// The stored tensor cannot serve this window (absent, wrong rank, wrong
    /// batch, or too short). Recompute from the cached `rope_deltas`.
    Recompute,
}

/// Decide whether a stored MRoPE `position_ids` tensor can serve the window
/// this forward pass needs, and which window to take.
///
/// Chunked prefill calls `forward` repeatedly with `cache_offset > 0`, so the
/// stored tensor covers the whole prompt while each call needs only
/// `[cache_offset, cache_offset + seq_len)`. Reuse is valid when the stored
/// tensor is 3-D `[3, batch, total_len]`, carries the same batch dimension as
/// this request, and is long enough to cover the window. Anything else falls
/// back to the delta-based recompute.
///
/// Mirrors mlx-vlm's `position_ids` reuse condition, which checks both
/// `shape[1] == batch_size` (Blaizzy/mlx-vlm#1040) and
/// `shape[-1] >= cache_offset + seq_length` (Blaizzy/mlx-vlm#1048), and slices
/// rather than recomputing when the stored tensor overshoots
/// (Blaizzy/mlx-vlm#1741).
///
/// Split out of `forward_with_mrope_state` so the reuse condition is unit
/// testable without a checkpoint.
pub fn mrope_position_source(
    stored_shape: Option<&[i32]>,
    batch: i32,
    seq_len: i32,
    cache_offset: i32,
) -> MRopePositionSource {
    let Some(shape) = stored_shape else {
        return MRopePositionSource::Recompute;
    };
    if shape.len() == 3 && shape[1] == batch && shape[2] >= cache_offset + seq_len {
        MRopePositionSource::SliceStored {
            start: cache_offset,
            end: cache_offset + seq_len,
        }
    } else {
        MRopePositionSource::Recompute
    }
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_full_attention_interval() -> usize {
    4
}
fn default_linear_num_value_heads() -> usize {
    64
}
fn default_linear_num_key_heads() -> usize {
    16
}
fn default_linear_key_head_dim() -> usize {
    192
}
fn default_linear_value_head_dim() -> usize {
    128
}
fn default_linear_conv_kernel_dim() -> usize {
    4
}
fn default_decoder_sparse_step() -> usize {
    1
}
fn default_true() -> bool {
    true
}

/// The YaRN rotation a Qwen 3.5 `rope_parameters` block declares
/// (Blaizzy/mlx-vlm#2649, #3215). Built by [`Qwen35Config::yarn`].
pub(crate) struct Qwen35Yarn {
    /// Float32 `[rope_dims / 2]` divisor table, the form
    /// `fast_rope_with_freqs` takes. Its reciprocal is transformers'
    /// `inv_freq`.
    pub(crate) freqs: UniquePtr<MlxArray>,
    /// Multiplies the rotated lanes of Q and K, and only those.
    pub(crate) attention_factor: f32,
}

/// The inverse frequencies the cos/sin MRoPE path multiplies positions by:
/// the reciprocal of a YaRN divisor table ([`Qwen35Yarn::freqs`]).
pub(crate) fn yarn_inv_freq(freqs: &MlxArray) -> Vec<f32> {
    mlxcel_core::utils::array_to_vec_f32(freqs)
        .into_iter()
        .map(|freq| 1.0 / freq)
        .collect()
}

/// The YaRN attention factor by the transformers rules
/// (`_compute_yarn_parameters`, mirrored by upstream's `_yarn_inv_freq`):
/// `attention_factor` when the block has one; else
/// `get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)` only
/// when both are non-zero; else `get_mscale(factor) = 0.1 * ln(factor) + 1`.
///
/// Deliberately not `rope_utils::yarn_rope_setup`'s multiplier, which follows
/// mlx-lm's `YarnRoPE`: that one ignores `attention_factor` and applies a
/// lone `mscale`.
fn qwen35_yarn_attention_factor(block: &serde_json::Value, factor: f64) -> f64 {
    let number = |key: &str| block.get(key).and_then(|value| value.as_f64());
    let get_mscale = |mscale: f64| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * mscale * factor.ln() + 1.0
        }
    };
    if let Some(declared) = number("attention_factor") {
        return declared;
    }
    match (number("mscale"), number("mscale_all_dim")) {
        (Some(mscale), Some(all_dim)) if mscale != 0.0 && all_dim != 0.0 => {
            get_mscale(mscale) / get_mscale(all_dim)
        }
        _ => get_mscale(1.0),
    }
}

/// The YaRN frequency table and attention factor, when `rope_parameters`
/// names `yarn` under `type` or `rope_type`; `Ok(None)` for every other
/// block, which keeps the plain `rope_theta` rotation.
///
/// Port of `Qwen3_5RotaryEmbedding` / `_yarn_inv_freq` in
/// <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py>
/// (Blaizzy/mlx-vlm#2649). The table comes from the shared
/// [`super::rope_utils::yarn_rope_setup`] over the rotary dims and
/// `rope_theta`, with `max_position_embeddings` as the original context
/// when the block names none, so the `--yarn-orig-ctx`, `--yarn-beta-fast`,
/// `--yarn-beta-slow` and `--yarn-ext-factor` knobs reach it. The
/// attention factor follows the transformers rules
/// ([`qwen35_yarn_attention_factor`]), except that with a resolved
/// extrapolation mix of 0 it is `--yarn-attn-factor`, as on the shared
/// path.
///
/// A block that names `yarn` and cannot build a table is a load error
/// naming the field, never a fallback to the unscaled rotation.
///
/// The inputs are the config's rotary geometry so the Qwen 3.5 MTP
/// drafter, whose `text_config` mirrors the target's, builds a
/// bit-identical table through this same code (issue #3479).
///
/// Used by: [`Qwen35Config::yarn`] and
/// `crate::models::drafter_loader::load_drafter` (the `qwen3_5_mtp` arm).
pub(crate) fn qwen35_yarn(
    rope_parameters: Option<&serde_json::Value>,
    rope_dims: i32,
    rope_theta: f32,
    max_position_embeddings: Option<usize>,
) -> Result<Option<Qwen35Yarn>, String> {
    use super::rope_overrides;
    use super::rope_utils::{RopeScalingSpec, yarn_rope_setup};

    let Some(block) = rope_parameters else {
        return Ok(None);
    };
    let spec = RopeScalingSpec::from_lookup(|key| block.get(key));
    if spec.rope_type() != "yarn" {
        return Ok(None);
    }

    let wrong_type = |key: &str, value: &serde_json::Value, expected: &str| {
        format!(
            "Qwen3.5 rope_parameters declares YaRN, but `{key}` must be {expected}, got {}",
            truncate_for_error(&value.to_string(), MAX_ERROR_VALUE_CHARS)
        )
    };
    for key in [
        "factor",
        "original_max_position_embeddings",
        "beta_fast",
        "beta_slow",
        "attention_factor",
        "mscale",
        "mscale_all_dim",
    ] {
        if let Some(value) = block.get(key)
            && !value.is_null()
            && !value.is_number()
        {
            return Err(wrong_type(key, value, "a number"));
        }
    }
    if let Some(value) = block.get("truncate")
        && !value.is_null()
        && !value.is_boolean()
    {
        return Err(wrong_type("truncate", value, "a boolean"));
    }
    let Some(factor) = block.get("factor").and_then(|value| value.as_f64()) else {
        return Err("Qwen3.5 rope_parameters declares YaRN, but `factor` is missing".to_string());
    };

    let dims = rope_dims.max(0) as usize;
    let train_ctx = max_position_embeddings.map(|ctx| ctx as f32);
    let (freqs, shared_multiplier) = yarn_rope_setup(&spec, dims, rope_theta, train_ctx)
        .map_err(|reason| format!("Qwen3.5 rope_parameters declares YaRN, but {reason}"))?;

    let ext_factor = rope_overrides::installed_yarn_knobs()
        .and_then(|knobs| knobs.ext_factor)
        .unwrap_or(1.0);
    let attention_factor = if ext_factor == 0.0 {
        shared_multiplier
    } else {
        qwen35_yarn_attention_factor(block, factor) as f32
    };
    if !(attention_factor.is_finite() && attention_factor > 0.0) {
        return Err(format!(
            "Qwen3.5 rope_parameters declares YaRN, but `attention_factor` resolves to \
             {attention_factor}, which is not a positive finite number"
        ));
    }

    // Qwen 3.5 is not on the `--rope-scaling` / `--rope-scale` /
    // `--rope-freq-scale` / `--rope-freq-base` seam, so an override that
    // carries any of those must keep failing `verify_applied`. One made
    // of `--yarn-*` knobs alone has just been consumed by the table.
    if let Some(over) = rope_overrides::installed()
        && over.scaling_type().is_none()
        && over.freq_base().is_none()
        && over.freq_scale().is_none()
    {
        rope_overrides::note_application();
    }

    Ok(Some(Qwen35Yarn {
        freqs,
        attention_factor,
    }))
}

impl Qwen35Config {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(100000.0)
    }

    fn partial_rotary_factor(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.25)
    }

    fn head_dim_resolved(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn rope_dims(&self) -> i32 {
        (self.head_dim_resolved() as f32 * self.partial_rotary_factor()) as i32
    }

    /// The YaRN frequency table and attention factor, when `rope_parameters`
    /// names `yarn` under `type` or `rope_type`; `Ok(None)` for every other
    /// block, which keeps the plain `rope_theta` rotation. See
    /// [`qwen35_yarn`], which this delegates to with this config's rotary
    /// geometry.
    ///
    /// Used by: `Qwen35Model::from_weights_impl` and
    /// `Qwen35StageModel::from_filtered_weights`, and through them every
    /// Qwen 3.5 loader (text, VLM, MiniCPM-V 4.6, tensor-parallel, pipeline
    /// stage).
    pub(crate) fn yarn(&self) -> Result<Option<Qwen35Yarn>, String> {
        qwen35_yarn(
            self.rope_parameters.as_ref(),
            self.rope_dims(),
            self.rope_theta(),
            self.max_position_embeddings,
        )
    }

    /// `rope_parameters.mrope_interleaved`, when the checkpoint spells it out
    /// as a JSON boolean.
    ///
    /// `None` means either the key is absent (every Qwen3.5 checkpoint and
    /// the text-only Qwen3.5 configs) or it is present but not a boolean.
    /// This permissive accessor is for call sites that only care about the
    /// `true`/absent common case; [`Qwen35Config::validate_supported`] uses
    /// the stricter [`Qwen35Config::mrope_interleaved_checked`] instead, so a
    /// wrong-typed value is a named error rather than silently equivalent to
    /// absent.
    pub fn mrope_interleaved(&self) -> Option<bool> {
        self.rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("mrope_interleaved"))
            .and_then(|v| v.as_bool())
    }

    /// Strict variant of [`Qwen35Config::mrope_interleaved`]: a present value
    /// that is not a JSON boolean (the string `"false"`, the number `0`, ...)
    /// is a named error instead of `Ok(None)`. On a release binary,
    /// `mrope_interleaved: "false"` and `mrope_interleaved: 0` both used to
    /// pass validation and load through the plain `.as_bool()` read, which is
    /// precisely the silently-wrong case `MropeInterleavedDisabled` exists to
    /// catch.
    fn mrope_interleaved_checked(&self) -> Result<Option<bool>, Qwen35UnsupportedConfig> {
        match self
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.get("mrope_interleaved"))
        {
            None => Ok(None),
            Some(value) => value.as_bool().map(Some).ok_or_else(|| {
                Qwen35UnsupportedConfig::MropeInterleavedWrongType(truncate_for_error(
                    &value.to_string(),
                    MAX_ERROR_VALUE_CHARS,
                ))
            }),
        }
    }

    /// Reject text-config values that mlxcel reads but cannot honour.
    ///
    /// Call this immediately after deserializing a Qwen3.5-family text config
    /// so an unimplementable checkpoint fails at load time with a named error
    /// rather than running with the wrong activation or the wrong RoPE layout.
    /// Absent keys are always accepted: they are the Qwen3.5 shape.
    pub fn validate_supported(&self) -> Result<(), Qwen35UnsupportedConfig> {
        if let Some(gate) = self.output_gate_type.as_deref() {
            // vLLM treats "swish" as an alias for "silu" and lowercases
            // neither before comparing; accept any casing of either spelling
            // so a checkpoint spelling it "SiLU" does not hard-fail a load
            // the implemented path handles correctly. "sigmoid" is the one
            // spelling that would change the math.
            if !gate.eq_ignore_ascii_case("silu") && !gate.eq_ignore_ascii_case("swish") {
                return Err(Qwen35UnsupportedConfig::OutputGateType(truncate_for_error(
                    gate,
                    MAX_ERROR_VALUE_CHARS,
                )));
            }
        }
        if self.mrope_interleaved_checked()? == Some(false) {
            return Err(Qwen35UnsupportedConfig::MropeInterleavedDisabled);
        }
        if let Some(types) = &self.layer_types {
            let known = types
                .iter()
                .all(|kind| kind == "full_attention" || kind == "linear_attention");
            if !known || types.len() != self.num_hidden_layers {
                return Err(Qwen35UnsupportedConfig::LayerTypes(truncate_for_error(
                    &format!("{types:?}"),
                    MAX_ERROR_VALUE_CHARS,
                )));
            }
        }
        Ok(())
    }

    /// Whether physical layer `layer_idx` is gated-delta (linear) attention:
    /// `layer_types` when the config lists it, `full_attention_interval`
    /// otherwise.
    ///
    /// Used by: every Qwen 3.5 layer builder (`Qwen35DecoderLayer`, the stage
    /// model, the tensor-parallel runtime) and the load-time log.
    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        match self
            .layer_types
            .as_ref()
            .and_then(|types| types.get(layer_idx))
        {
            Some(kind) => kind == "linear_attention",
            None => !(layer_idx + 1).is_multiple_of(self.full_attention_interval),
        }
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        !self.mlp_only_layers.contains(&layer_idx)
            && self.num_experts > 0
            && (layer_idx + 1).is_multiple_of(self.decoder_sparse_step)
    }

    /// Convert to Qwen3NextConfig for reusing shared components
    pub fn to_qwen3next_config(&self) -> Qwen3NextConfig {
        Qwen3NextConfig {
            model_type: self.model_type.clone(),
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            intermediate_size: self.intermediate_size,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim_resolved(),
            linear_num_value_heads: self.linear_num_value_heads,
            linear_num_key_heads: self.linear_num_key_heads,
            linear_key_head_dim: self.linear_key_head_dim,
            linear_value_head_dim: self.linear_value_head_dim,
            linear_conv_kernel_dim: self.linear_conv_kernel_dim,
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            decoder_sparse_step: self.decoder_sparse_step,
            moe_intermediate_size: self.moe_intermediate_size,
            shared_expert_intermediate_size: self.shared_expert_intermediate_size,
            mlp_only_layers: self.mlp_only_layers.clone(),
            full_attention_interval: self.full_attention_interval,
            rms_norm_eps: self.rms_norm_eps,
            vocab_size: self.vocab_size,
            rope_theta: self.rope_theta(),
            partial_rotary_factor: self.partial_rotary_factor(),
            max_position_embeddings: self.max_position_embeddings,
            norm_topk_prob: self.norm_topk_prob,
            tie_word_embeddings: self.tie_word_embeddings,
            attention_bias: self.attention_bias,
            quantization: self.quantization.clone(),
        }
    }
}

/// Whether a Qwen 3.5-family config's GDN geometry satisfies the Metal
/// chain-parity kernel's shape contract
/// ([`crate::models::gated_delta::supports_metal_gated_delta_kernel`]).
///
/// Free function (rather than a method taking `&self`) so it can be
/// exercised against a bare [`Qwen35Config`] in unit tests without
/// constructing a full [`Qwen35Model`] with real weights.
///
/// Used by: [`Qwen35Model::supports_chain_parity_kernel`]
fn qwen35_config_supports_chain_parity_kernel(config: &Qwen35Config) -> bool {
    crate::models::gated_delta::supports_metal_gated_delta_kernel(
        config.linear_num_key_heads as i32,
        config.linear_num_value_heads as i32,
        config.linear_key_head_dim as i32,
        config.linear_value_head_dim as i32,
    )
}

// GatedDeltaNet - Qwen3.5 variant with separate projections.
/// GatedDeltaNet for Qwen3.5 with separate in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
#[allow(dead_code)]
pub(crate) struct Qwen35GatedDeltaNet {
    hidden_size: usize,
    num_v_heads: usize,
    num_k_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_kernel_size: usize,
    conv_dim: usize,

    conv1d_weight: UniquePtr<MlxArray>,
    in_proj_qkv: UnifiedLinear,
    in_proj_z: UnifiedLinear,
    in_proj_b: UnifiedLinear,
    in_proj_a: UnifiedLinear,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    norm: RMSNormGated,
    out_proj: UnifiedLinear,
    /// [`GatedDeltaOptions::preserve_precision`] of [`Self::forward`]. Off
    /// unless an installed loop asks for it
    /// ([`LoopInstall::preserve_delta_precision`]).
    preserve_precision: bool,
}

#[cfg(test)]
pub(crate) struct Qwen35LinearDebugTensors {
    pub qkv: UniquePtr<MlxArray>,
    pub z: UniquePtr<MlxArray>,
    pub b_proj: UniquePtr<MlxArray>,
    pub a: UniquePtr<MlxArray>,
    pub conv_out: UniquePtr<MlxArray>,
    pub q: UniquePtr<MlxArray>,
    pub k: UniquePtr<MlxArray>,
    pub v: UniquePtr<MlxArray>,
    pub beta: UniquePtr<MlxArray>,
    pub g: UniquePtr<MlxArray>,
    pub gated_out: UniquePtr<MlxArray>,
    pub normed_out: UniquePtr<MlxArray>,
    pub projected: UniquePtr<MlxArray>,
}

impl Qwen35GatedDeltaNet {
    /// The options of every gated-delta update of this layer. Decode, the
    /// verify pass and the rollback replay must run the same ones, or their
    /// states part.
    fn delta_options(&self) -> GatedDeltaOptions {
        GatedDeltaOptions {
            preserve_precision: self.preserve_precision,
            ..GatedDeltaOptions::default()
        }
    }

    pub(crate) fn forward(
        &self,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
        cache: Option<&mut GatedDeltaCache>,
    ) -> UniquePtr<MlxArray> {
        // Standalone Qwen3.5 follows mlx-lm create_ssm_mask(): no mask when
        // all tokens are valid. The tensor-parallel path keeps the forced mask
        // in forward_hidden_tp() for CUDA parity.
        let out = self.forward_hidden_internal(inputs, mask, cache, false);
        self.out_proj.forward(&out)
    }

    pub(crate) fn forward_hidden_tp(
        &self,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
        cache: Option<&mut GatedDeltaCache>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_internal(inputs, mask, cache, true)
    }

    fn forward_hidden_internal(
        &self,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
        mut cache: Option<&mut GatedDeltaCache>,
        force_ops_path: bool,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs);
        let b = shape[0];
        let s = shape[1];

        let forced_mask = if force_ops_path && mask.is_none() {
            Some(mlxcel_core::ones(&[b, s], dtype::BOOL))
        } else {
            None
        };
        let effective_mask = forced_mask.as_deref().or(mask);

        // Separate projections (different from Qwen3Next's combined projections)
        let qkv = self.in_proj_qkv.forward(inputs);
        let z = self.in_proj_z.forward(inputs);
        let z = mlxcel_core::reshape(&z, &[b, s, self.num_v_heads as i32, self.head_v_dim as i32]);
        let b_proj = self.in_proj_b.forward(inputs);
        let a = self.in_proj_a.forward(inputs);

        // Get conv state from cache
        let input_dtype = mlxcel_core::array_dtype(&qkv);
        let conv_state = if let Some(ref c) = cache {
            c.conv_state
                .as_ref()
                .and_then(|s| {
                    let s = s.as_ref().unwrap();
                    let state_shape = mlxcel_core::array_shape(s);
                    // Guard: reinitialize if batch dimension doesn't match (continuous batching)
                    if state_shape[0] != b {
                        None
                    } else {
                        Some(mlxcel_core::copy(s))
                    }
                })
                .unwrap_or_else(|| {
                    mlxcel_core::zeros(
                        &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                        input_dtype,
                    )
                })
        } else {
            mlxcel_core::zeros(
                &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                input_dtype,
            )
        };

        // Guard: discard mask if batch dimension doesn't match (continuous batching).
        // Uses guarded_mask consistently for both the conv masking and gated_delta_update.
        let guarded_mask = effective_mask.filter(|m| {
            let mask_shape = mlxcel_core::array_shape(m);
            mask_shape[0] == b
        });

        // Apply mask if present (mask qkv before conv)
        let qkv = if let Some(m) = guarded_mask {
            let m_exp = mlxcel_core::expand_dims(m, -1);
            let zero = mlxcel_core::full_f32(&[1], 0.0, input_dtype);
            mlxcel_core::where_cond(&m_exp, &qkv, &zero)
        } else {
            qkv
        };

        // Concatenate with conv state
        let conv_input = concatenate(&conv_state, &qkv, 1);

        // Update cache with new conv state: a fresh buffer, scheduled now on a
        // long prefill so this layer's full conv_input is not held until the
        // caches are evaluated after the forward (see the helper).
        if let Some(c) = cache.as_deref_mut() {
            let n_keep = (self.conv_kernel_size - 1) as i32;
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &conv_input,
                n_keep,
            ));
        }

        // Apply conv1d with SiLU activation
        let conv_out = mlxcel_core::conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = silu(&conv_out);

        // Split conv output into q, k, v
        // Note: MLX slice with stop=-1 means dim_size-1 (excludes last), not "to end"
        // Use actual conv_out seq length for correct slicing
        let conv_out_shape = mlxcel_core::array_shape(&conv_out);
        let conv_seq = conv_out_shape[1];
        let q_out = mlxcel_core::slice(&conv_out, &[0, 0, 0], &[b, conv_seq, self.key_dim as i32]);
        let k_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, self.key_dim as i32],
            &[b, conv_seq, (2 * self.key_dim) as i32],
        );
        let v_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, (2 * self.key_dim) as i32],
            &[b, conv_seq, self.conv_dim as i32],
        );

        // Reshape to heads
        let q = mlxcel_core::reshape(
            &q_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let k = mlxcel_core::reshape(
            &k_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let v = mlxcel_core::reshape(
            &v_out,
            &[b, s, self.num_v_heads as i32, self.head_v_dim as i32],
        );

        // Get recurrent state from cache
        // Guard: discard cached state if batch dimension doesn't match (continuous batching)
        let state = cache.as_ref().and_then(|c| {
            c.state_cache.as_ref().and_then(|s| {
                let s = s.as_ref().unwrap();
                let state_shape = mlxcel_core::array_shape(s);
                if state_shape[0] != b {
                    None
                } else {
                    Some(mlxcel_core::copy(s))
                }
            })
        });

        // L2-normalize q/k on the fused rms_norm kernel, with the reference
        // l2norm eps (mlx-lm `normalize_qk`, same as Qwen3Next).
        let inv_scale = (self.head_k_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        // Run gated delta update (use guarded_mask which is None if batch dims mismatch)
        let (out, new_state) = gated_delta_update_with_options(
            &q,
            &k,
            &v,
            &a,
            &b_proj,
            &self.a_log,
            &self.dt_bias,
            state.as_deref(),
            guarded_mask,
            self.delta_options(),
        );

        // Update cache state
        if let Some(c) = cache {
            c.state_cache = Some(new_state);
            c.advance(s);
        }

        // Apply norm with gating
        let out = self.norm.forward(&out, Some(&z));
        mlxcel_core::reshape(&out, &[b, s, -1])
    }

    /// Variant of [`forward_hidden_internal`] that also captures a
    /// per-layer snapshot suitable for `rollback_speculative_cache`.
    ///
    /// Mirrors the `gdn_sink` parameter in upstream
    /// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py (Qwen3_5GatedDeltaNet)
    /// The snapshot is captured *before* `gated_delta_update`
    /// runs, holding the same per-step inputs and the pre-block recurrent
    /// state — exactly what is needed to replay the block over a truncated
    /// `[B, n]` slice during DFlash rollback.
    ///
    /// Apple Silicon precision (`docs/apple-silicon-precision.md`):
    /// captured `q/k/v/a/b/conv_input` retain their bf16/f16 dtype from the
    /// projections; `init_state`, when present, stays float32. The rollback
    /// path must preserve these dtypes to avoid numerical drift from the
    /// cold-pass reference the drafter was trained against.
    ///
    /// Used by: `Qwen35Model::forward_speculative`
    fn forward_hidden_internal_with_capture(
        &self,
        layer_idx: usize,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
        mut cache: Option<&mut GatedDeltaCache>,
        snapshot_sink: &mut Vec<GdnRollbackSnapshot>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs);
        let b = shape[0];
        let s = shape[1];

        // Projections — keep bf16/f16 throughout.
        let qkv = self.in_proj_qkv.forward(inputs);
        let z = self.in_proj_z.forward(inputs);
        let z = mlxcel_core::reshape(&z, &[b, s, self.num_v_heads as i32, self.head_v_dim as i32]);
        let b_proj = self.in_proj_b.forward(inputs);
        let a = self.in_proj_a.forward(inputs);

        let input_dtype = mlxcel_core::array_dtype(&qkv);

        // Reproduce the conv-state handling from `forward_hidden_internal`.
        let conv_state = if let Some(ref c) = cache {
            c.conv_state
                .as_ref()
                .and_then(|s| {
                    let s_ref = s.as_ref().unwrap();
                    let state_shape = mlxcel_core::array_shape(s_ref);
                    if state_shape[0] != b {
                        None
                    } else {
                        Some(mlxcel_core::copy(s_ref))
                    }
                })
                .unwrap_or_else(|| {
                    mlxcel_core::zeros(
                        &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                        input_dtype,
                    )
                })
        } else {
            mlxcel_core::zeros(
                &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
                input_dtype,
            )
        };

        let guarded_mask = mask.filter(|m| {
            let mask_shape = mlxcel_core::array_shape(m);
            mask_shape[0] == b
        });

        // Apply mask to qkv (matches non-capture path).
        let qkv = if let Some(m) = guarded_mask {
            let m_exp = mlxcel_core::expand_dims(m, -1);
            let zero = mlxcel_core::full_f32(&[1], 0.0, input_dtype);
            mlxcel_core::where_cond(&m_exp, &qkv, &zero)
        } else {
            qkv
        };

        // Build the full conv input. The snapshot stores this in its entirety
        // so rollback can re-derive `conv_state` from any acceptance window.
        let conv_input = concatenate(&conv_state, &qkv, 1);

        // Update the cache's `conv_state` from the verify-pass tail — same as
        // the non-capture path; if the drafter later rejects this block, the
        // rollback path will overwrite this with the per-row trimmed window.
        if let Some(c) = cache.as_deref_mut() {
            let n_keep = (self.conv_kernel_size - 1) as i32;
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &conv_input,
                n_keep,
            ));
        }

        // Conv1d + SiLU.
        let conv_out = mlxcel_core::conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = silu(&conv_out);

        let conv_out_shape = mlxcel_core::array_shape(&conv_out);
        let conv_seq = conv_out_shape[1];
        let q_out = mlxcel_core::slice(&conv_out, &[0, 0, 0], &[b, conv_seq, self.key_dim as i32]);
        let k_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, self.key_dim as i32],
            &[b, conv_seq, (2 * self.key_dim) as i32],
        );
        let v_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, (2 * self.key_dim) as i32],
            &[b, conv_seq, self.conv_dim as i32],
        );

        let q = mlxcel_core::reshape(
            &q_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let k = mlxcel_core::reshape(
            &k_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let v = mlxcel_core::reshape(
            &v_out,
            &[b, s, self.num_v_heads as i32, self.head_v_dim as i32],
        );

        // Pre-block recurrent state (float32 when present), guarded against
        // continuous-batching dim mismatch — identical to the non-capture path.
        let init_state = cache.as_ref().and_then(|c| {
            c.state_cache.as_ref().and_then(|s| {
                let s_ref = s.as_ref().unwrap();
                let state_shape = mlxcel_core::array_shape(s_ref);
                if state_shape[0] != b {
                    None
                } else {
                    Some(mlxcel_core::copy(s_ref))
                }
            })
        });

        // L2-normalize q/k (preserves the verify-pass dtype).
        let inv_scale = (self.head_k_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        // Capture the snapshot BEFORE the gated_delta_update consumes/mutates
        // the recurrent state. The drafter uses these to replay over the
        // accepted prefix.
        let snapshot_init_state = init_state.as_ref().map(|s| mlxcel_core::copy(s));
        snapshot_sink.push(GdnRollbackSnapshot {
            layer_idx,
            q: mlxcel_core::copy(&q),
            k: mlxcel_core::copy(&k),
            v: mlxcel_core::copy(&v),
            a: mlxcel_core::copy(&a),
            b: mlxcel_core::copy(&b_proj),
            init_state: snapshot_init_state,
            conv_input: mlxcel_core::copy(&conv_input),
        });

        // Run the gated-delta update for the full verify block through the
        // CHAIN-PARITY kernel (issue #1165): the standard kernel carries
        // float32 state across the block and quantizes once at the end,
        // which is not bit-identical to the per-token quantization of the
        // classic decode chain the verify argmax must match at temperature
        // 0. The parity kernel rounds the state through the storage dtype
        // after every in-block step, so a T=K verify block equals K
        // single-token decode steps bit-for-bit (and equals the standard
        // kernel exactly at T=1).
        let (out, new_state) = gated_delta_update_chain_parity_with_options(
            &q,
            &k,
            &v,
            &a,
            &b_proj,
            &self.a_log,
            &self.dt_bias,
            init_state.as_deref(),
            guarded_mask,
            self.delta_options(),
        );

        if let Some(c) = cache {
            c.state_cache = Some(new_state);
            c.advance(s);
        }

        let out = self.norm.forward(&out, Some(&z));
        let reshaped = mlxcel_core::reshape(&out, &[b, s, -1]);
        self.out_proj.forward(&reshaped)
    }

    #[cfg(test)]
    pub(crate) fn debug_prefill_no_cache(
        &self,
        inputs: &MlxArray,
        mask: Option<&MlxArray>,
    ) -> Qwen35LinearDebugTensors {
        let shape = mlxcel_core::array_shape(inputs);
        let b = shape[0];
        let s = shape[1];

        let qkv = self.in_proj_qkv.forward(inputs);
        let z = self.in_proj_z.forward(inputs);
        let z_reshaped =
            mlxcel_core::reshape(&z, &[b, s, self.num_v_heads as i32, self.head_v_dim as i32]);
        let b_proj = self.in_proj_b.forward(inputs);
        let a = self.in_proj_a.forward(inputs);

        let input_dtype = mlxcel_core::array_dtype(&qkv);
        let conv_state = mlxcel_core::zeros(
            &[b, (self.conv_kernel_size - 1) as i32, self.conv_dim as i32],
            input_dtype,
        );
        let guarded_mask = mask.filter(|m| mlxcel_core::array_shape(m)[0] == b);
        let qkv_masked = if let Some(m) = guarded_mask {
            let m_exp = mlxcel_core::expand_dims(m, -1);
            let zero = mlxcel_core::full_f32(&[1], 0.0, input_dtype);
            mlxcel_core::where_cond(&m_exp, &qkv, &zero)
        } else {
            mlxcel_core::copy(&qkv)
        };
        let conv_input = concatenate(&conv_state, &qkv_masked, 1);
        let conv_out = mlxcel_core::conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = silu(&conv_out);

        let conv_seq = mlxcel_core::array_shape(&conv_out)[1];
        let q_out = mlxcel_core::slice(&conv_out, &[0, 0, 0], &[b, conv_seq, self.key_dim as i32]);
        let k_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, self.key_dim as i32],
            &[b, conv_seq, (2 * self.key_dim) as i32],
        );
        let v_out = mlxcel_core::slice(
            &conv_out,
            &[0, 0, (2 * self.key_dim) as i32],
            &[b, conv_seq, self.conv_dim as i32],
        );

        let q = mlxcel_core::reshape(
            &q_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let k = mlxcel_core::reshape(
            &k_out,
            &[b, s, self.num_k_heads as i32, self.head_k_dim as i32],
        );
        let v = mlxcel_core::reshape(
            &v_out,
            &[b, s, self.num_v_heads as i32, self.head_v_dim as i32],
        );

        let inv_scale = (self.head_k_dim as f32).powf(-0.5);
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        let beta = mlxcel_core::sigmoid(&b_proj);
        let g = crate::models::gated_delta::compute_g(&self.a_log, &a, &self.dt_bias);
        let (gated_out, _) =
            crate::models::gated_delta::gated_delta_ops(&q, &k, &v, &g, &beta, None, guarded_mask);
        let normed_out = self.norm.forward(&gated_out, Some(&z_reshaped));
        let normed_out = mlxcel_core::reshape(&normed_out, &[b, s, -1]);
        let projected = self.out_proj.forward(&normed_out);

        Qwen35LinearDebugTensors {
            qkv,
            z: z_reshaped,
            b_proj,
            a,
            conv_out,
            q,
            k,
            v,
            beta,
            g,
            gated_out,
            normed_out,
            projected,
        }
    }

    fn from_weights(
        weights: &WeightMap,
        config: &Qwen35Config,
        prefix: &str,
    ) -> Result<Self, String> {
        let hidden_size = config.hidden_size;
        let num_v_heads = config.linear_num_value_heads;
        let num_k_heads = config.linear_num_key_heads;
        let head_k_dim = config.linear_key_head_dim;
        let head_v_dim = config.linear_value_head_dim;
        let key_dim = head_k_dim * num_k_heads;
        let value_dim = head_v_dim * num_v_heads;
        let conv_kernel_size = config.linear_conv_kernel_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let group_size = config.group_size();
        let bits = config.bits();

        let conv1d_weight = weights
            .get(&format!("{}.conv1d.weight", prefix))
            .map(|w| {
                let shape = mlxcel_core::array_shape(w);
                if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                    mlxcel_core::swap_axes(w, -1, -2)
                } else {
                    mlxcel_core::copy(w)
                }
            })
            .ok_or_else(|| format!("Missing conv1d weight: {}", prefix))?;

        // Qwen3.5 uses separate projections instead of combined
        let in_proj_qkv = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_qkv", prefix),
            group_size,
            bits,
        )?;
        let in_proj_z = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_z", prefix),
            group_size,
            bits,
        )?;
        let in_proj_b = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_b", prefix),
            group_size,
            bits,
        )?;
        let in_proj_a = UnifiedLinear::from_weights(
            weights,
            &format!("{}.in_proj_a", prefix),
            group_size,
            bits,
        )?;

        let dt_bias = weights
            .get(&format!("{}.dt_bias", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing dt_bias: {}", prefix))?;

        let a_log = weights
            .get(&format!("{}.A_log", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing A_log: {}", prefix))?;

        let norm_weight = weights
            .get(&format!("{}.norm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing norm weight: {}", prefix))?;

        let out_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.out_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            hidden_size,
            num_v_heads,
            num_k_heads,
            head_k_dim,
            head_v_dim,
            key_dim,
            value_dim,
            conv_kernel_size,
            conv_dim,
            conv1d_weight,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            dt_bias,
            a_log,
            norm: RMSNormGated::new(norm_weight, config.rms_norm_eps),
            out_proj,
            preserve_precision: false,
        })
    }
}

// Decoder Layer.
/// Attention variant for Qwen3.5
pub(crate) enum Qwen35AttentionVariant {
    FullAttention(Qwen3NextAttention),
    Linear(Qwen35GatedDeltaNet),
}

/// MLP variant for Qwen3.5
pub(crate) enum Qwen35MLPVariant {
    Dense(MLP),
    MoE(SparseMoeBlock),
}

pub(crate) struct Qwen35DecoderLayer {
    pub(crate) is_linear: bool,
    pub(crate) attention: Qwen35AttentionVariant,
    pub(crate) mlp: Qwen35MLPVariant,
    pub(crate) input_layernorm: RMSNorm,
    pub(crate) post_attention_layernorm: RMSNorm,
    /// The SenseNova-Loop residual routers of a layer inside the `mhc`
    /// range; `None` on every other Qwen 3.5 checkpoint, which keeps the
    /// plain residual block.
    pub(crate) mhc: Option<MhcPair>,
}

/// The full-attention geometry of `layers`, for the prefill mask choice
/// (#3051); `None` when the slice holds no full-attention layer.
pub(crate) fn full_attention_geometry(layers: &[Qwen35DecoderLayer]) -> Option<PrefillAttention> {
    layers.iter().find_map(|layer| match &layer.attention {
        Qwen35AttentionVariant::FullAttention(attn) => Some(attn.prefill_attention()),
        Qwen35AttentionVariant::Linear(_) => None,
    })
}

impl Qwen35DecoderLayer {
    fn forward<C: HybridLayerCache>(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut C,
        position_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.residual_block(x, |normed| match &self.attention {
            Qwen35AttentionVariant::Linear(attn) => cache
                .with_gated_delta_mut(|c| attn.forward(normed, mask, Some(c)))
                .unwrap_or_else(|| attn.forward(normed, mask, None)),
            Qwen35AttentionVariant::FullAttention(attn) => {
                if let Some(c) = cache.as_attention_mut() {
                    attn.forward_with_position_ids(normed, c, mask, position_ids)
                } else {
                    let mut temp_cache = KVCache::new();
                    attn.forward_with_position_ids(normed, &mut temp_cache, mask, position_ids)
                }
            }
        })
    }

    /// The decoder block around one attention call: `attend` takes the
    /// `input_layernorm` output and returns the attention output.
    ///
    /// The plain block is `h = x + attend(norm(x)); h + mlp(norm(h))`, the
    /// exact op sequence every Qwen 3.5 checkpoint ran before the SenseNova
    /// port. A layer with [`MhcPair`] routers runs the routed block instead
    /// ([`MhcPair::forward_block`]).
    ///
    /// Used by: [`Self::forward`] and `Qwen35Model`'s batched decode, so the
    /// router covers both.
    fn residual_block(
        &self,
        x: &MlxArray,
        attend: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(mhc) = &self.mhc {
            return mhc.forward_block(
                x,
                |branch| self.input_layernorm.forward(branch),
                attend,
                |branch| self.mlp_forward(&self.post_attention_layernorm.forward(branch)),
            );
        }
        let normed = self.input_layernorm.forward(x);
        let r = attend(&normed);
        let h = mlxcel_core::add(x, &r);
        let mlp_out = self.mlp_forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp_out)
    }

    fn mlp_forward(&self, normed: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.mlp {
            Qwen35MLPVariant::Dense(mlp) => mlp.forward(normed),
            Qwen35MLPVariant::MoE(moe) => moe.forward(normed),
        }
    }

    /// Speculative-capture variant of [`Self::forward`]. When this layer is
    /// linear-attention, also pushes a [`GdnRollbackSnapshot`] into
    /// `snapshot_sink`; attention layers behave identically to `forward`.
    ///
    /// used by `Qwen35Model::forward_speculative` to drive the
    /// DFlash drafter without duplicating the prefill / decode forward path.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_capture<C: HybridLayerCache>(
        &self,
        layer_idx: usize,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut C,
        position_ids: Option<&MlxArray>,
        snapshot_sink: &mut Vec<GdnRollbackSnapshot>,
        row_valid_ends: Option<&[i32]>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);

        let r = match &self.attention {
            Qwen35AttentionVariant::Linear(attn) => cache
                .with_gated_delta_mut(|c| {
                    attn.forward_hidden_internal_with_capture(
                        layer_idx,
                        &normed,
                        mask,
                        Some(c),
                        snapshot_sink,
                    )
                })
                .unwrap_or_else(|| {
                    attn.forward_hidden_internal_with_capture(
                        layer_idx,
                        &normed,
                        mask,
                        None,
                        snapshot_sink,
                    )
                }),
            // MTP target-verify pass: full-attention layers
            // compute per-query-position causal attention so the verify
            // logits stay bit-aligned with single-token decode. Mirrors
            // upstream `Qwen3_5DecoderLayer.__call__`'s `target_verify=True`
            // propagation into `Qwen3_5Attention`.
            Qwen35AttentionVariant::FullAttention(attn) => {
                if let Some(c) = cache.as_attention_mut() {
                    attn.forward_with_position_ids_verify(
                        &normed,
                        c,
                        mask,
                        position_ids,
                        true,
                        row_valid_ends,
                    )
                } else {
                    let mut temp_cache = KVCache::new();
                    attn.forward_with_position_ids_verify(
                        &normed,
                        &mut temp_cache,
                        mask,
                        position_ids,
                        true,
                        row_valid_ends,
                    )
                }
            }
        };

        let h = mlxcel_core::add(x, &r);

        let mlp_out = match &self.mlp {
            Qwen35MLPVariant::Dense(mlp) => mlp.forward(&self.post_attention_layernorm.forward(&h)),
            Qwen35MLPVariant::MoE(moe) => moe.forward(&self.post_attention_layernorm.forward(&h)),
        };
        #[cfg(test)]
        if !self.is_linear {
            super::qwen3_next::verify_rope::capture::record("mlp", &mlp_out);
        }
        mlxcel_core::add(&h, &mlp_out)
    }

    /// `yarn` is the model's [`Qwen35Config::yarn`], resolved once by the
    /// caller; each full-attention layer takes its own handle on the table.
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen35Config,
        qn_config: &Qwen3NextConfig,
        yarn: Option<&Qwen35Yarn>,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);
        let is_linear = config.is_linear_layer(layer_idx);

        let attention = if is_linear {
            Qwen35AttentionVariant::Linear(Qwen35GatedDeltaNet::from_weights(
                weights,
                config,
                &format!("{}.linear_attn", prefix),
            )?)
        } else {
            let mut attn = Qwen3NextAttention::from_weights(
                weights,
                qn_config,
                &format!("{}.self_attn", prefix),
            )?;
            if let Some(yarn) = yarn {
                attn.set_yarn_rope(mlxcel_core::copy(&yarn.freqs), yarn.attention_factor);
            }
            Qwen35AttentionVariant::FullAttention(attn)
        };

        let mlp = if config.is_moe_layer(layer_idx) {
            Qwen35MLPVariant::MoE(SparseMoeBlock::from_weights(
                weights,
                qn_config,
                &format!("{}.mlp", prefix),
            )?)
        } else {
            Qwen35MLPVariant::Dense(MLP::from_weights(
                weights,
                qn_config,
                &format!("{}.mlp", prefix),
            )?)
        };

        let input_norm_weight = weights
            .get(&format!("{}.input_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing input_layernorm: {}", prefix))?;

        let post_norm_weight = weights
            .get(&format!("{}.post_attention_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing post_attention_layernorm: {}", prefix))?;

        Ok(Self {
            is_linear,
            attention,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm_weight, config.rms_norm_eps),
            mhc: None,
        })
    }
}

// Speculative Decoding Hooks.
/// Per-GDN-layer snapshot captured during a verify-pass forward.
///
/// Stores everything needed to replay [`gated_delta_update`] against the same
/// inputs but truncated to the accepted prefix, so the recurrent linear-attention
/// state can be rolled back to the position of the last accepted token.
///
/// Field shapes (with batch `B`, verify-pass block length `S`):
/// - `q`, `k`: `[B, S, num_k_heads, head_k_dim]` — already RMSNorm-scaled.
/// - `v`: `[B, S, num_v_heads, head_v_dim]`.
/// - `a`, `b`: `[B, S, num_v_heads]` — pre-sigmoid `b`, raw `a`.
/// - `init_state`: `[B, num_v_heads, head_v_dim, head_k_dim]` (float32) or `None`
///   when the layer entered the block with no recurrent state.
/// - `conv_input`: `[B, S + conv_kernel_size - 1, conv_dim]` — concatenated
///   prev-conv-state + qkv. Used to recover the post-rollback `conv_state` window.
/// - `layer_idx`: which visit this snapshot belongs to (for replay); the
///   decoder layer itself unless a loop is installed.
///
/// Dtype policy (Apple Silicon precision rules — `docs/apple-silicon-precision.md`):
/// the captured tensors retain the dtype produced by the verify-pass kernels
/// (typically bf16 / f16 for activations; float32 for `init_state`). The rollback
/// path must NOT promote them to float32, otherwise the rewound state diverges
/// from the cold-pass result that DFlash's drafter expects.
///
/// Used by: `Qwen35Model::forward_speculative`, `Qwen35Model::rollback_speculative_cache`
pub struct GdnRollbackSnapshot {
    pub layer_idx: usize,
    pub q: UniquePtr<MlxArray>,
    pub k: UniquePtr<MlxArray>,
    pub v: UniquePtr<MlxArray>,
    pub a: UniquePtr<MlxArray>,
    pub b: UniquePtr<MlxArray>,
    pub init_state: Option<UniquePtr<MlxArray>>,
    pub conv_input: UniquePtr<MlxArray>,
}

/// Verify-pass output for the speculative path.
///
/// Returned by [`Qwen35Model::forward_speculative`]. The `hidden_states` vector
/// is ordered to match the `capture_layer_ids` argument so the DFlash drafter
/// can directly call `concat(hidden_states, axis=-1)` to obtain its
/// `5 * hidden_size`-wide projection input. The `gdn_states` vector is ordered
/// by layer index over linear-attention layers only (skipping full-attention
/// layers), matching the per-position correspondence used by upstream
/// `rollback_speculative_cache` in https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py.
///
/// Used by: DFlash round loop (sub-12), `Qwen35Model::rollback_speculative_cache`
pub struct VerifyOutput {
    pub logits: UniquePtr<MlxArray>,
    pub hidden_states: Vec<UniquePtr<MlxArray>>,
    pub gdn_states: Vec<GdnRollbackSnapshot>,
}

// Qwen3.5 Model.
pub struct Qwen35Model {
    pub(crate) embed_tokens: UnifiedEmbedding,
    pub(crate) layers: Vec<Qwen35DecoderLayer>,
    pub(crate) norm: RMSNorm,
    pub(crate) lm_head: Option<UnifiedLinear>,
    pub(crate) config: Qwen35Config,
    /// Physical layer index of every visit, in execution order. The identity
    /// `0..num_hidden_layers` for every Qwen 3.5 checkpoint; the plan of a
    /// looped family ([`Self::install_visits`]). Every per-sequence cache
    /// vector, KV-mode table and state-kind list is indexed by visit.
    execution_plan: Vec<usize>,
    /// The first full-attention visit, whose KV offset sizes the prefill
    /// mask; `None` when the model has no full-attention layer.
    fa_visit: Option<usize>,
    /// Whether the model runs anything but the identity plan of plain
    /// layers; set once by [`Self::install_visits`].
    looped: bool,
    /// The state injection in front of a looped plan's core entries.
    boundary: Option<LoopBoundary>,
    /// Why the speculative paths refuse the installed loop; `None` when they
    /// run it.
    speculative_refusal: Option<&'static str>,
    /// Mixed layer state of the id-less single-sequence run (a bare
    /// `forward`, the CLI speculative targets and benchmarks). A scheduler
    /// sequence's state is the layer state its pool entry holds (issue
    /// #3254, #3327).
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
    /// Per-sequence MRoPE state (mlx-vlm PR #1095). Each row
    /// in a server batch needs its own delta — the legacy fallback slot
    /// preserves CLI/single-row behavior when no `SequenceId` is plumbed.
    mrope_state: MRopeState,
}

impl Qwen35Model {
    pub(crate) fn preserve_norm_input_dtype(&mut self) {
        self.norm.preserve_input_dtype();
        for layer in &mut self.layers {
            layer.input_layernorm.preserve_input_dtype();
            layer.post_attention_layernorm.preserve_input_dtype();
            if let Qwen35AttentionVariant::FullAttention(attn) = &mut layer.attention {
                attn.preserve_norm_input_dtype();
            }
        }
    }

    fn forward_internal<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_internal_at(
            input_ids,
            input_embeddings,
            caches,
            position_ids,
            RowSelection::All,
        )
    }

    /// [`Self::forward_internal`] that projects only the positions `rows`
    /// selects through the final norm and the LM head: `[batch, 1, vocab]`
    /// logits unless it selects all of them.
    ///
    /// A prefill samples only the last real position, so the full
    /// `[batch, seq_len, vocab]` projection is pure transient: at a 28K-token
    /// prompt and the 248K-entry Qwen 3.5 vocabulary it is about 14 GB in
    /// bf16, the largest single buffer of the prefill (issue #3045). The
    /// final norm is per row, so slicing before it gives the same row.
    fn forward_internal_at<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<&MlxArray>,
        rows: RowSelection<'_>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_at(
            input_ids,
            input_embeddings,
            caches,
            position_ids,
            rows,
            None,
        );
        self.project(&h)
    }

    /// The embedding table, when it is also the output head: what a
    /// vocabulary subset head takes its rows from.
    ///
    /// Used by: ACE-Music (`musicgen::ace_music::stages`)
    pub(crate) fn tied_head_table(&self) -> Result<&UnifiedEmbedding, String> {
        match &self.lm_head {
            Some(_) => Err("the output head is not tied to the embedding table".to_string()),
            None => Ok(&self.embed_tokens),
        }
    }

    /// Logits for final-norm hidden states.
    fn project(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        #[cfg(test)]
        super::prefill_test_support::record_projected_rows(mlxcel_core::array_shape(h)[1]);
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(h),
            None => self.embed_tokens.as_linear(h),
        }
    }

    /// [`Self::forward_internal_at`] without the head: the final-norm hidden
    /// states of the positions `rows` selects.
    fn hidden_at<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [C],
        position_ids: Option<&MlxArray>,
        rows: RowSelection<'_>,
        taps: Option<&mut VisitTaps<'_>>,
    ) -> UniquePtr<MlxArray> {
        let h = match input_embeddings {
            Some(embeds) => mlxcel_core::copy(embeds),
            None => self.embed_tokens.forward(input_ids),
        };
        self.hidden_from_embeddings(h, caches, position_ids, rows, taps)
    }

    /// What a layer keeps per sequence.
    fn layer_kind(&self, is_linear: bool) -> LayerStateKind {
        if is_linear {
            LayerStateKind::Recurrent
        } else {
            LayerStateKind::Full
        }
    }

    /// One row's layer state must hold a layer per decoder layer, of the
    /// kind the layer is, before anything is forwarded over it.
    fn check_state_row(&self, row_idx: usize, row: &[LayerState]) -> Result<(), String> {
        if row.len() != self.execution_plan.len() {
            return Err(format!(
                "Qwen 3.5 forward: row {row_idx} holds {} layers of state, the model has {}",
                row.len(),
                self.execution_plan.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(self.visit_layers()).enumerate() {
            if !state.matches_kind(&self.layer_kind(layer.is_linear)) {
                return Err(format!(
                    "Qwen 3.5 forward: cache kind mismatch for row {row_idx}, layer {layer_idx}: \
                     {} storage",
                    state.storage_name()
                ));
            }
        }
        Ok(())
    }

    /// The absolute position of the next token of one row's state.
    fn row_position(&self, row: &[LayerState]) -> i32 {
        self.fa_offset(row, |state| state.as_kv().map_or(0, |kv| kv.offset))
    }

    fn batch_states_uniform(&self, rows: &[&mut [LayerState]]) -> bool {
        self.visit_layers().enumerate().all(|(layer_idx, layer)| {
            if layer.is_linear {
                let recurrent: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        row[layer_idx]
                            .as_recurrent()
                            .expect("preflighted recurrent layer state")
                    })
                    .collect();
                super::recurrent_batch::recurrent_slots_uniform(&recurrent, &GATED_DELTA_SLOTS)
            } else {
                true
            }
        })
    }

    fn decode_position_ids_for_row(
        &self,
        seq_id: SequenceId,
        caches: &[LayerState],
    ) -> Option<UniquePtr<MlxArray>> {
        let cache_offset = caches
            .iter()
            .find_map(|cache| cache.as_kv().map(|kv| kv.offset))
            .unwrap_or(0);
        self.mrope_state.with_entry(Some(seq_id), |entry| {
            let stored_shape = entry
                .position_ids
                .as_ref()
                .map(|positions| mlxcel_core::array_shape(positions));
            match mrope_position_source(stored_shape.as_deref(), 1, 1, cache_offset) {
                MRopePositionSource::SliceStored { start, end } => {
                    let stored = entry
                        .position_ids
                        .as_ref()
                        .expect("stored MRoPE position source");
                    Some(mlxcel_core::slice(stored, &[0, 0, start], &[3, 1, end]))
                }
                MRopePositionSource::Recompute => Self::compute_decode_position_ids_with_delta(
                    entry.rope_deltas,
                    1,
                    1,
                    cache_offset,
                ),
            }
        })
    }

    fn forward_rows_with_states(
        &self,
        input_ids: &MlxArray,
        seq_ids: &[SequenceId],
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let outputs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                let input =
                    mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, shape[1]]);
                let positions = self.mrope_state.with_entry(Some(seq_ids[row]), |entry| {
                    let offset = state
                        .iter()
                        .find_map(|cache| cache.as_kv().map(|kv| kv.offset))
                        .unwrap_or(0);
                    let stored_shape = entry
                        .position_ids
                        .as_ref()
                        .map(|stored| mlxcel_core::array_shape(stored));
                    match mrope_position_source(stored_shape.as_deref(), 1, shape[1], offset) {
                        MRopePositionSource::SliceStored { start, end } => {
                            let stored = entry
                                .position_ids
                                .as_ref()
                                .expect("stored MRoPE position source");
                            Some(mlxcel_core::slice(stored, &[0, 0, start], &[3, 1, end]))
                        }
                        MRopePositionSource::Recompute => {
                            Self::compute_decode_position_ids_with_delta(
                                entry.rope_deltas,
                                1,
                                shape[1],
                                offset,
                            )
                        }
                    }
                });
                self.forward_internal(&input, None, state, positions.as_deref())
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }

    fn forward_batched_decode_with_layer_states(
        &self,
        input_ids: &MlxArray,
        seq_ids: &[SequenceId],
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        if !self.batch_states_uniform(rows) {
            return self.forward_rows_with_states(input_ids, seq_ids, rows);
        }
        let position_ids: Vec<_> = seq_ids
            .iter()
            .copied()
            .zip(rows.iter())
            .map(|(seq_id, caches)| self.decode_position_ids_for_row(seq_id, caches))
            .collect();
        let has_mrope = position_ids.iter().any(Option::is_some);

        let starts: Vec<i32> = rows.iter().map(|row| self.row_position(row)).collect();
        let h = self.embed_tokens.forward(input_ids);
        let h = self.run_visits(
            h,
            self.execution_plan.len(),
            || starts,
            |layer_idx, layer, h| {
                layer.residual_block(h, |normed| match &layer.attention {
                    Qwen35AttentionVariant::Linear(attn) => {
                        let states: Vec<_> = rows
                            .iter()
                            .map(|row| {
                                row[layer_idx]
                                    .as_recurrent()
                                    .expect("preflighted recurrent layer state")
                            })
                            .collect();
                        let mut stacked =
                            super::recurrent_batch::stack_gated_delta_from_recurrent(&states)
                                .expect("preflighted Qwen3.5 gated-delta states");
                        let output = attn.forward(normed, None, Some(&mut stacked));
                        let mut rec_rows: Vec<_> = rows
                            .iter_mut()
                            .map(|row| {
                                row[layer_idx]
                                    .as_recurrent_mut()
                                    .expect("preflighted recurrent layer state")
                            })
                            .collect();
                        super::recurrent_batch::split_gated_delta_into_recurrent(
                            &stacked,
                            &mut rec_rows,
                        );
                        output
                    }
                    Qwen35AttentionVariant::FullAttention(attn) if !has_mrope => {
                        let mut caches: Vec<_> = rows
                            .iter_mut()
                            .map(|row| {
                                row[layer_idx]
                                    .as_kv_mut()
                                    .expect("preflighted attention layer state")
                            })
                            .collect();
                        attn.forward_batched_decode(normed, &mut caches, "Qwen3.5", layer_idx)
                    }
                    Qwen35AttentionVariant::FullAttention(attn) => {
                        let outputs: Vec<_> = rows
                            .iter_mut()
                            .enumerate()
                            .map(|(row, caches)| {
                                let input = mlxcel_core::slice(
                                    normed,
                                    &[row as i32, 0, 0],
                                    &[row as i32 + 1, 1, i32::MAX],
                                );
                                let cache = caches[layer_idx]
                                    .as_kv_mut()
                                    .expect("preflighted attention layer state");
                                attn.forward_with_position_ids(
                                    &input,
                                    cache,
                                    None,
                                    position_ids[row].as_deref(),
                                )
                            })
                            .collect();
                        mlxcel_core::concatenate_many(
                            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
                            0,
                        )
                    }
                })
            },
        );
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    fn make_internal_caches(&self) -> Vec<Qwen3NextCache> {
        self.visit_layers()
            .enumerate()
            .map(|(layer_idx, l)| {
                if l.is_linear {
                    Qwen3NextCache::Linear(GatedDeltaCache::new())
                } else {
                    Qwen3NextCache::Attention(KVCache::new_with_mode(
                        self.kv_cache_layer_modes.mode_for_layer(layer_idx),
                    ))
                }
            })
            .collect()
    }

    /// Construct a fresh heterogeneous cache vec for the DFlash
    /// speculative round loop.
    ///
    /// Distinct name from the trait
    /// [`LanguageModel::make_caches`] (which returns `Vec<KVCache>` —
    /// empty for Qwen 3.5 because the model owns its caches
    /// internally) so callers outside this module can pick the right
    /// variant unambiguously. The speculative round-loop driver needs
    /// `Vec<Qwen3NextCache>` (the heterogeneous attention +
    /// linear-attention cache shape that `forward_speculative` /
    /// `rollback_speculative_cache` expect).
    ///
    /// Used by:
    /// [`crate::server::batch::speculative_burst::run_dflash_on_qwen35`]
    /// for both `Qwen35Model` and `Qwen35VLModel` text-only DFlash bursts
    pub(crate) fn make_speculative_caches(&self) -> Vec<Qwen3NextCache> {
        self.make_internal_caches()
    }

    /// Public test seam: construct the heterogeneous attention +
    /// linear-attention cache vector the verify pass expects.
    ///
    /// Functionally identical to [`Self::make_speculative_caches`], exposed
    /// so out-of-crate integration tests (notably the
    /// verify-vs-decode logit-parity test in `tests/`) can drive
    /// [`Self::forward_speculative`] directly without going through the
    /// server burst dispatch. Not intended for production callers — the
    /// server path uses `make_speculative_caches` internally.
    #[doc(hidden)]
    pub fn make_speculative_caches_for_test(&self) -> Vec<Qwen3NextCache> {
        self.make_internal_caches()
    }

    /// Whether this checkpoint's GDN geometry satisfies the Metal chain-parity
    /// kernel's shape contract (`dk >= 32 && dk % 32 == 0 && hv % hk == 0`,
    /// [`crate::models::gated_delta::supports_metal_gated_delta_kernel`]).
    ///
    /// MTP speculative decoding's temperature-0 byte-identity guarantee rests
    /// entirely on `gated_delta_update_chain_parity` taking the Metal kernel
    /// path (issue #1165). `metal_is_available()` alone does not imply that:
    /// a shape outside the kernel's contract silently falls back to the
    /// ops-based path, which carries float32 state across a verify block
    /// instead of rounding per step, forfeiting byte-identity with no signal.
    /// Callers that gate MTP eligibility on Metal availability must also
    /// check this so an incompatible checkpoint declines to classic decode
    /// instead of silently violating the exactness contract.
    ///
    /// Used by: `speculative_burst::mtp_capable_target`
    pub(crate) fn supports_chain_parity_kernel(&self) -> bool {
        qwen35_config_supports_chain_parity_kernel(&self.config)
    }

    /// Whether MTP may engage on this checkpoint at `block_size`.
    ///
    /// The **whole** Qwen 3.5 MTP eligibility condition, static and
    /// measured, behind one call: Metal availability and the gated-delta
    /// geometry (which decide whether the chain-parity kernel is reachable
    /// at all), then [`Self::probe_block_chain_exactness`] for everything
    /// else in the forward. Deliberately not three separate predicates for
    /// callers to assemble: the server burst gate and the out-of-crate
    /// `mlxcel` CLI gate previously checked different subsets, and the CLI
    /// was missing the geometry half.
    ///
    /// The probe runs at most once per (model, block width) per process
    /// through
    /// [`mtp_exactness_gate`](crate::models::speculative_exactness::mtp_exactness_gate),
    /// which also owns the decline logging and the
    /// `MLXCEL_MTP_ALLOW_INEXACT` override. The static checks are first so
    /// a host that cannot run the kernel never pays for a measurement.
    ///
    /// Used by: `speculative_burst::mtp_capable_target`, the offline
    /// `run_offline_mtp` gate.
    pub fn mtp_exactness_allows(&self, block_size: usize) -> bool {
        if !mlxcel_core::metal_is_available() || !self.supports_chain_parity_kernel() {
            return false;
        }
        let key = ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Qwen35,
            block_size: block_size as u32,
            hidden_size: self.config.hidden_size as u32,
            num_hidden_layers: self.config.num_hidden_layers as u32,
        };
        mtp_exactness_gate(key, || self.probe_block_chain_exactness(block_size))
    }

    /// Whether the **DFlash** burst may engage at `block_size` verify rows on
    /// this host (issue #1935).
    ///
    /// Deliberately not [`Self::mtp_exactness_allows`]: that gate's first
    /// precondition is `metal_is_available()`, because Qwen 3.5 MTP's
    /// byte-identity rests on the Metal chain-parity gated-delta kernel. The
    /// DFlash burst runs on CUDA too, where that precondition would decline
    /// every burst without measuring one, so this entry point is the measured
    /// half alone: [`Self::probe_block_chain_exactness`], memoized per
    /// (model, width) per process by
    /// [`mtp_exactness_gate`](crate::models::speculative_exactness::mtp_exactness_gate),
    /// which also owns the decline log line, the `qmv_wide` retry and the
    /// `MLXCEL_MTP_ALLOW_INEXACT` override.
    ///
    /// What this catches on GB10 with `qwen3.5-4b-4bit`: at widths 2 and 4 the
    /// verify block is byte-identical to the chain and the burst engages, and
    /// at 8 and 16 it is not (229971 of 496640 logit bytes differ at block
    /// position 0), which is the `M * B >= 8` switch from `qmv` to
    /// `qmm_sm80` in MLX's CUDA quantized dispatch. That is a real numerical
    /// difference between two kernels rather than a defect, so the burst
    /// declines there instead of serving text that differs from classic
    /// decode.
    ///
    /// Used by: `DFlashTargetModel::exactness_allows` for `Qwen35Model` and
    /// `Qwen35VLModel`, which the server burst gate reads.
    pub fn dflash_exactness_allows(&self, block_size: usize) -> bool {
        let key = ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::Qwen35,
            block_size: block_size as u32,
            hidden_size: self.config.hidden_size as u32,
            num_hidden_layers: self.config.num_hidden_layers as u32,
        };
        mtp_exactness_gate(key, || self.probe_block_chain_exactness(block_size))
    }

    /// Measure, on this loaded checkpoint, whether a `T = block_size`
    /// verify block produces byte-identical logits to `block_size`
    /// consecutive single-token decode steps.
    ///
    /// This is the runtime half of the MTP exactness gate. The static
    /// half ([`Self::supports_chain_parity_kernel`] plus Metal
    /// availability) covers the gated-delta kernel; it cannot cover the
    /// quantized projections, whose `M = 1` versus `M = K` kernel choice
    /// is decided inside MLX by GPU generation, quantization mode,
    /// operand size and the block width. Measured rather than predicted,
    /// for the reasons in
    /// [`crate::models::speculative_exactness`].
    ///
    /// Repeated over [`PROBE_DRAWS`] independent synthetic inputs, and
    /// any single divergence is the answer. One draw is not enough: a
    /// kernel pair can differ by only a byte or two out of ten thousand,
    /// and at that amplitude whether *any* byte differs is itself
    /// draw-dependent, so a single input can read `equal` for arms that
    /// are genuinely on different kernels (measured at op level on
    /// 2026-08-17: mxfp4 group 32 at 5120 -> 5120 moves 1 to 11 bytes of
    /// 10240 depending on the draw, where the affine row at the same
    /// shape moves 39%). Model-level amplification across 60-odd layers
    /// makes a false `equal` far less likely here than at op level, but
    /// "less likely" is not the property a correctness gate should rest
    /// on when extra draws cost about a second each.
    ///
    /// Cost: per draw, two 8-token prefills plus `block_size + 1`
    /// forwards on throwaway caches. Measured on
    /// `models/qwen3.8-27b-4bit` on an M1 Ultra: 4.9 s for the first call
    /// in a process and 1.3 s for a later one at a different width, the
    /// difference being MLX's one-time kernel compilation for these
    /// shapes. Callers memoize through
    /// [`crate::models::speculative_exactness::mtp_exactness_gate`] and
    /// the server warms it at worker startup, so it runs once per
    /// process and never on the request path.
    ///
    /// Both arms use fresh internal caches and `&self`, so no
    /// per-sequence server state is touched.
    ///
    /// Used by: [`Self::mtp_exactness_allows`], and the
    /// `metal_block_vs_chain_op_parity` diagnostic's model-level sibling.
    pub fn probe_block_chain_exactness(&self, block_size: usize) -> BlockChainExactness {
        // No sliding layer in this family, so no long draw of its own.
        let lengths = draws::prompt_lengths(probe_prompt_len_for_host(), PROBE_DRAWS, None);
        let verdict = self.probe_block_chain_exactness_at(block_size, &lengths);
        if !verdict.is_equal() {
            return verdict;
        }
        // On CUDA a verify block can match the chain right after prefill and
        // still part from it dozens of tokens later: a block-only kernel
        // difference that rounds one bf16 element differently at some
        // positions and not others lands in the KV cache and stays there
        // (#1935, #2191). One block right after a clean prefill read `Equal`
        // at widths 2 and 4 at every prompt length from 8 to 512 while the
        // served path diverged, so CUDA also walks blocks and the chain
        // together well past the prompt. Metal keeps the short draws only.
        if mlxcel_core::cuda_is_available() {
            return self.probe_long_walk(block_size, self.config.vocab_size);
        }
        BlockChainExactness::Equal
    }

    /// The short draws of [`Self::probe_block_chain_exactness`] at the given
    /// prompt lengths, one draw per entry.
    ///
    /// Used by: [`Self::probe_block_chain_exactness`] and the exactness survey test.
    pub fn probe_block_chain_exactness_at(
        &self,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = self.config.vocab_size;
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        draws::run_draws(prompt_lengths, |draw, prompt_len| {
            self.probe_one_draw(block_size, vocab, draw, prompt_len)
        })
    }

    /// One (prompt, block) draw of [`Self::probe_block_chain_exactness`].
    fn probe_one_draw(
        &self,
        block_size: usize,
        vocab: usize,
        draw: usize,
        prompt_len: usize,
    ) -> BlockChainExactness {
        // Synthetic ids, varied per draw. Kernel *dispatch* does not
        // depend on the values (it is a function of shape, dtype,
        // quantization mode and `M`), but whether a small last-ulp
        // difference lands on a byte that differs does, which is the
        // whole reason for more than one draw. Wrapped into the
        // vocabulary so a tiny test config stays valid.
        let salt = draw * 977 + 1;
        let wrap =
            |i: usize, stride: usize, offset: usize| ((i * stride + offset + salt) % vocab) as i32;
        let prompt: Vec<i32> = (0..prompt_len).map(|i| wrap(i, 7, 1)).collect();
        let block: Vec<i32> = (0..block_size).map(|i| wrap(i, 13, 3)).collect();

        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let position_bytes = |logits: &MlxArray, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let row = mlxcel_core::slice(logits, &[0, index, 0], &[shape[0], index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&row)
        };

        // Chain arm: prefill, then one token at a time. This is the
        // shape classic decode runs, and it is the contract's reference.
        let mut chain_caches = self.make_internal_caches();
        let _ = self.forward_speculative(&as_input(&prompt), &mut chain_caches, &[]);
        let mut chain_positions: Vec<Vec<u8>> = Vec::with_capacity(block_size);
        for token in &block {
            let out = self.forward_speculative(&as_input(&[*token]), &mut chain_caches, &[]);
            chain_positions.push(position_bytes(&out.logits, 0));
        }

        // Block arm: fresh caches, same prefill, the whole block at once.
        let mut block_caches = self.make_internal_caches();
        let _ = self.forward_speculative(&as_input(&prompt), &mut block_caches, &[]);
        let out = self.forward_speculative(&as_input(&block), &mut block_caches, &[]);
        let block_positions: Vec<Vec<u8>> = (0..block_size)
            .map(|i| position_bytes(&out.logits, i as i32))
            .collect();

        compare_block_against_chain(&block_positions, &chain_positions)
    }

    /// The probe's long draw: a prefill, then [`PROBE_LONG_WALK`] synthetic
    /// tokens fed both as full-accept verify blocks of `block_size` and one
    /// token at a time, every block row compared in logit bytes against the
    /// chain step for the same token. Mirrors Gemma 4's long buffered draw
    /// (`Gemma4TextConfig::mtp_probe_prompt_lengths`). Rows are compared as
    /// each block lands, so memory stays at one block of logits.
    fn probe_long_walk(&self, block_size: usize, vocab: usize) -> BlockChainExactness {
        let wrap = |i: usize, stride: usize, offset: usize| ((i * stride + offset) % vocab) as i32;
        let prompt: Vec<i32> = (0..probe_prompt_len_for_host())
            .map(|i| wrap(i, 7, 5))
            .collect();
        let walk: Vec<i32> = (0..PROBE_LONG_WALK).map(|i| wrap(i, 31, 11)).collect();
        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let position_bytes = |logits: &MlxArray, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let row = mlxcel_core::slice(logits, &[0, index, 0], &[shape[0], index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&row)
        };

        let mut chain_caches = self.make_internal_caches();
        let _ = self.forward_speculative(&as_input(&prompt), &mut chain_caches, &[]);
        let mut block_caches = self.make_internal_caches();
        let _ = self.forward_speculative(&as_input(&prompt), &mut block_caches, &[]);

        for (start, block) in walk.chunks(block_size).enumerate() {
            let out = self.forward_speculative(&as_input(block), &mut block_caches, &[]);
            let block_positions: Vec<Vec<u8>> = (0..block.len())
                .map(|i| position_bytes(&out.logits, i as i32))
                .collect();
            let chain_positions: Vec<Vec<u8>> = block
                .iter()
                .map(|token| {
                    let step =
                        self.forward_speculative(&as_input(&[*token]), &mut chain_caches, &[]);
                    position_bytes(&step.logits, 0)
                })
                .collect();
            match compare_block_against_chain(&block_positions, &chain_positions) {
                BlockChainExactness::Diverges {
                    position,
                    differing_bytes,
                    total_bytes,
                } => {
                    return BlockChainExactness::Diverges {
                        position: start * block_size + position,
                        differing_bytes,
                        total_bytes,
                    };
                }
                BlockChainExactness::Equal => {}
                other => return other,
            }
        }
        BlockChainExactness::Equal
    }

    /// Turn the CUDA per-row verify RoPE on or off on every full-attention
    /// layer, so a test can show what the probe sees with the fix reverted.
    #[cfg(test)]
    pub(crate) fn set_verify_rope_rows_for_test(&mut self, on: bool) {
        for layer in &mut self.layers {
            if let Qwen35AttentionVariant::FullAttention(ref mut attn) = layer.attention {
                attn.verify_rope_rows = on;
            }
        }
    }

    fn split_batched_cache(cache: &Qwen3NextCache, batch_idx: usize) -> Qwen3NextCache {
        match cache {
            Qwen3NextCache::Attention(kv) => {
                let mut split = KVCache::new_with_mode(kv.mode);
                split.offset = kv.offset;
                split.keys = kv.keys.as_ref().map(|keys| {
                    mlxcel_core::slice(
                        keys,
                        &[batch_idx as i32, 0, 0, 0],
                        &[
                            batch_idx as i32 + 1,
                            mlxcel_core::array_shape(keys)[1],
                            kv.offset,
                            mlxcel_core::array_shape(keys)[3],
                        ],
                    )
                });
                split.values = kv.values.as_ref().map(|values| {
                    mlxcel_core::slice(
                        values,
                        &[batch_idx as i32, 0, 0, 0],
                        &[
                            batch_idx as i32 + 1,
                            mlxcel_core::array_shape(values)[1],
                            kv.offset,
                            mlxcel_core::array_shape(values)[3],
                        ],
                    )
                });
                Qwen3NextCache::Attention(split)
            }
            Qwen3NextCache::Linear(gd) => {
                let mut split = GatedDeltaCache::new();
                split.offset = gd.offset;
                split.conv_state = gd.conv_state.as_ref().map(|state| {
                    let shape = mlxcel_core::array_shape(state);
                    mlxcel_core::slice(
                        state,
                        &[batch_idx as i32, 0, 0],
                        &[batch_idx as i32 + 1, shape[1], shape[2]],
                    )
                });
                split.state_cache = gd.state_cache.as_ref().map(|state| {
                    let shape = mlxcel_core::array_shape(state);
                    mlxcel_core::slice(
                        state,
                        &[batch_idx as i32, 0, 0, 0],
                        &[batch_idx as i32 + 1, shape[1], shape[2], shape[3]],
                    )
                });
                Qwen3NextCache::Linear(split)
            }
        }
    }

    fn make_layer_states(&self) -> Vec<LayerState> {
        self.visit_layers()
            .enumerate()
            .map(|(layer_idx, layer)| {
                if layer.is_linear {
                    fresh_gated_delta_layer_state()
                } else {
                    LayerState::Kv(KVCache::new_with_mode(
                        self.kv_cache_layer_modes.mode_for_layer(layer_idx),
                    ))
                }
            })
            .collect()
    }

    /// One padded batched prefill over fresh sequences: a single `[B, L]`
    /// forward over one batched cache, split per row into each sequence's
    /// layer state. Returns the logits of the positions `selected` names.
    fn forward_batched_prefill(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
        selected: RowSelection<'_>,
    ) -> UniquePtr<MlxArray> {
        debug_assert!(self.configured_attention_kv_modes_all_fp16());
        let mut batched_caches = self.make_internal_caches();
        let logits = self.forward_internal_at(input_ids, None, &mut batched_caches, None, selected);
        for (batch_idx, row) in rows.iter_mut().enumerate() {
            for (layer, cache) in row.iter_mut().zip(&batched_caches) {
                *layer = match Self::split_batched_cache(cache, batch_idx) {
                    Qwen3NextCache::Attention(kv) => LayerState::Kv(kv),
                    Qwen3NextCache::Linear(delta) => gated_delta_into_layer_state(delta),
                };
            }
        }
        logits
    }

    fn configured_attention_kv_modes_all_fp16(&self) -> bool {
        let Some(modes) = self.kv_cache_layer_modes.clone_modes() else {
            return true;
        };
        self.visit_layers().enumerate().all(|(layer_idx, layer)| {
            layer.is_linear
                || modes.get(layer_idx).copied().unwrap_or(KVCacheMode::Fp16) == KVCacheMode::Fp16
        })
    }

    /// The id-less multi-row forward: every row runs on the fallback slot in
    /// turn, the semantics the `KVCache`-slice entry always had without ids.
    fn forward_batched_rows_sequential(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let input_0 = mlxcel_core::slice(input_ids, &[0, 0], &[1, shape[1]]);
        let mut result = self.forward_with_sequence_id(&input_0, None, batch_caches[0], None);
        for (i, caches) in batch_caches.iter_mut().enumerate().skip(1) {
            let input_i = mlxcel_core::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, shape[1]]);
            let logits_i = self.forward_with_sequence_id(&input_i, None, caches, None);
            result = mlxcel_core::concatenate(&result, &logits_i, 0);
        }
        result
    }

    /// Run `f` over one sequence's layer state: the pool's slice for a
    /// scheduler sequence, or the fallback slot for an id-less run.
    fn with_sequence_caches<R>(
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
            "Qwen 3.5 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    fn forward_with_sequence_caches(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches_at(input_ids, input_embeddings, seq_id, None)
    }

    /// [`Self::forward_with_sequence_caches`] with the `last_pos` projection
    /// of [`Self::forward_internal_at`].
    ///
    /// Used by: the three `forward_last_logits*` overrides, which the
    /// engine's prefill (CLI and server) calls for every prompt piece.
    fn forward_with_sequence_caches_at(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        self.with_sequence_caches(None, |sequence_caches| {
            self.forward_with_mrope_state(
                input_ids,
                input_embeddings,
                sequence_caches,
                None,
                last_pos,
            )
        })
    }

    fn forward_with_mrope_state(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_with_mrope_state(
            input_ids,
            input_embeddings,
            caches,
            seq_id,
            last_pos,
            None,
        );
        self.project(&h)
    }

    /// [`Self::forward_with_mrope_state`] without the head.
    fn hidden_with_mrope_state(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [LayerState],
        seq_id: Option<SequenceId>,
        last_pos: Option<usize>,
        taps: Option<&mut VisitTaps<'_>>,
    ) -> UniquePtr<MlxArray> {
        let cache_offset = caches
            .iter()
            .find_map(|c| c.as_kv().map(|kv| kv.offset))
            .unwrap_or(0);

        let ids_shape = mlxcel_core::array_shape(input_ids);
        let batch = ids_shape[0];
        let seq_len = ids_shape[1];

        // Resolve position_ids through `mrope_position_source`, which carries
        // the reuse condition and its upstream lineage
        // (Blaizzy/mlx-vlm#1040, Blaizzy/mlx-vlm#1048, Blaizzy/mlx-vlm#1741).
        //
        // The MRoPE entry is resolved per `SequenceId` so a row that just
        // finished a VL prefill cannot poison a subsequent text-only
        // sequence's decode delta.
        let position_ids = self.mrope_state.with_entry(seq_id, |entry| {
            let stored_shape = entry
                .position_ids
                .as_ref()
                .map(|stored_pos| mlxcel_core::array_shape(stored_pos));
            match mrope_position_source(stored_shape.as_deref(), batch, seq_len, cache_offset) {
                MRopePositionSource::SliceStored { start, end } => {
                    let stored_pos = entry
                        .position_ids
                        .as_ref()
                        .expect("SliceStored is only returned for a stored tensor");
                    let shape = stored_shape
                        .as_ref()
                        .expect("SliceStored is only returned for a stored tensor");
                    Some(mlxcel_core::slice(
                        stored_pos,
                        &[0, 0, start],
                        &[shape[0], shape[1], end],
                    ))
                }
                // Stored ids are absent or no longer cover this window; fall
                // back to delta-based compute.
                MRopePositionSource::Recompute => Self::compute_decode_position_ids_with_delta(
                    entry.rope_deltas,
                    batch,
                    seq_len,
                    cache_offset,
                ),
            }
        });

        self.hidden_at(
            input_ids,
            input_embeddings,
            caches,
            position_ids.as_deref(),
            last_pos.into(),
            taps,
        )
    }

    /// One row's final-norm hidden states over its layer state, for a caller
    /// with an output head of its own. The state advances exactly as it does
    /// in [`LanguageModel::forward_layer_state`], which projects the same
    /// hidden states.
    ///
    /// `last_pos` keeps that position's row alone, as `[1, 1, hidden]`.
    ///
    /// # Errors
    ///
    /// When `input_ids` is not `[1, length]` with at least one token,
    /// `last_pos` is outside it, the state is not this model's, or the tokens
    /// leave the position limit. All are checked before any cache moves.
    ///
    /// Used by: ACE-Music (`musicgen::ace_music::stages`)
    pub(crate) fn forward_layer_state_hidden(
        &self,
        input_ids: &MlxArray,
        state: &mut [LayerState],
        last_pos: Option<usize>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let length = one_row_length(input_ids)?;
        if let Some(pos) = last_pos.filter(|&pos| pos >= length as usize) {
            return Err(format!(
                "Qwen 3.5 hidden states: position {pos} of {length} tokens"
            ));
        }
        self.check_forward_row(0, state, length)?;
        Ok(self.hidden_with_mrope_state(input_ids, None, state, None, last_pos, None))
    }

    /// What must hold for a row before its caches move: the state is this
    /// model's and the next `length` positions exist.
    fn check_forward_row(
        &self,
        row_idx: usize,
        row: &[LayerState],
        length: i32,
    ) -> Result<(), String> {
        self.check_state_row(row_idx, row)?;
        self.check_positions(self.row_position(row), length)
            .map_err(|reason| format!("Qwen 3.5 forward: row {row_idx}: {reason}"))
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, Qwen35Config), String> {
        crate::models::ace_music_loop::refuse_plain_load(model_dir.as_ref())?;
        Self::load_impl(model_dir.as_ref(), None)
    }

    /// [`Self::load`] for a loader that installs a looped plan on the result
    /// ([`Self::install_visits`]): until it does, each layer runs once.
    ///
    /// Used by: `ace_music_loop::load`
    pub(crate) fn load_physical_layers(model_dir: &Path) -> Result<(Self, Qwen35Config), String> {
        Self::load_impl(model_dir, None)
    }

    /// Load an exported text backbone: a checkpoint saved from the inner
    /// `Qwen3_5TextModel` (MOSS-Image's prompt conditioner) rather than the
    /// HF causal-LM wrapper.
    ///
    /// Differs from [`Self::load`] in three ways, all scoped to this entry
    /// point so a normal text checkpoint loads exactly as before:
    /// - the bare `embed_tokens.*` / `layers.*` / `norm.*` layout gets its
    ///   `model.` wrapper back;
    /// - a missing `lm_head.weight` with `tie_word_embeddings=false` is
    ///   accepted (the caller reads hidden states, never logits);
    /// - `extra_quantization` (MOSS-Image nests it under
    ///   `moss_image_mlx.quantization`) is used when `text_config` carries no
    ///   `quantization` block of its own.
    ///
    /// Used by: `imagegen::moss_image::text_encoder::TextEncoder`.
    pub(crate) fn load_text_backbone<P: AsRef<Path>>(
        model_dir: P,
        extra_quantization: Option<&serde_json::Value>,
    ) -> Result<(Self, Qwen35Config), String> {
        crate::models::ace_music_loop::refuse_plain_load(model_dir.as_ref())?;
        Self::load_impl(
            model_dir.as_ref(),
            Some(TextBackbone {
                quantization: extra_quantization,
            }),
        )
    }

    fn load_impl(
        model_dir: &Path,
        backbone: Option<TextBackbone<'_>>,
    ) -> Result<(Self, Qwen35Config), String> {
        tracing::info!("[Qwen3.5] Loading config...");
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let v: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Handle text_config indirection (VLM wrapper format)
        let mut text_config_val = if let Some(tc) = v.get("text_config") {
            tc.clone()
        } else {
            v.clone()
        };

        // `layer_types` must agree with `full_attention_interval` when both
        // are declared (#3217); the parsed struct cannot tell a declared
        // interval from its serde default.
        validate_layer_types_declaration(&text_config_val).map_err(|e| e.to_string())?;

        // Merge quantization from top level if text_config doesn't have it
        if text_config_val.get("quantization").is_none() && v.get("quantization").is_some() {
            text_config_val
                .as_object_mut()
                .unwrap()
                .insert("quantization".to_string(), v["quantization"].clone());
        }
        // …or from an exported backbone's own metadata.
        if text_config_val.get("quantization").is_none()
            && let Some(quantization) = backbone.as_ref().and_then(|b| b.quantization)
        {
            text_config_val
                .as_object_mut()
                .ok_or_else(|| "config.json text_config must be an object".to_string())?
                .insert("quantization".to_string(), quantization.clone());
        }

        // FP8 releases carry no `quantization` block at all. The vendor layout
        // declares `quantization_config: {quant_method: "fp8", ...}` with raw
        // E4M3 bytes and a per-128x128-block inverse scale; the compressed-
        // tensors layout declares `quant_method: "compressed-tensors"` with
        // `format: "float-quantized"` and a per-channel or per-block
        // `.weight_scale`. Both are converted to MLX-native mxfp8 below, so the
        // config has to declare that layout before the model constructor reads
        // it.
        let fp8 = crate::models::fp8_checkpoint_quantization(&v)?;
        if let Some(detected) = fp8 {
            crate::models::merge_fp8_quantization(&mut text_config_val, detected)?;
        }
        // An NVFP4 export from ModelOpt or compressed-tensors has no
        // `quantization` block either; its linears are repacked to MLX native
        // NVFP4 by `load_text_weights` below.
        crate::models::merge_modelopt_nvfp4_quantization(
            &mut text_config_val,
            &v,
            Some(model_dir),
        )?;

        // A Prism Hadamard pack declares its rotated-module manifest at the top
        // level. Parse and validate it before the text config so the pack's
        // tied output is reflected in the parsed config, and so the staged
        // scope covers exactly the model construction below.
        let hadamard = mlxcel_core::hadamard::manifest_from_config(&v)?;
        if hadamard.is_some() {
            let tied_output = v.get("tied_output").and_then(|value| value.as_bool()) == Some(true);
            let object = text_config_val
                .as_object_mut()
                .ok_or_else(|| "config.json text_config must be an object".to_string())?;
            if tied_output {
                object.insert(
                    "tie_word_embeddings".to_string(),
                    serde_json::Value::Bool(true),
                );
            } else if !object.contains_key("tie_word_embeddings")
                && let Some(tie) = v.get("tie_word_embeddings")
            {
                object.insert("tie_word_embeddings".to_string(), tie.clone());
            }
        }

        let config: Qwen35Config = serde_json::from_value(text_config_val)
            .map_err(|e| format!("Failed to parse config: {}", e))?;
        config.validate_supported().map_err(|e| e.to_string())?;

        tracing::info!(
            "[Qwen3.5] Config loaded: {} layers ({} full attention, {} linear attention)",
            config.num_hidden_layers,
            (0..config.num_hidden_layers)
                .filter(|&i| !config.is_linear_layer(i))
                .count(),
            (0..config.num_hidden_layers)
                .filter(|&i| config.is_linear_layer(i))
                .count(),
        );

        tracing::info!("[Qwen3.5] Loading weights...");
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // An exported backbone carries the bare layout (`embed_tokens.*`,
        // `layers.*`, `norm.*`) where every HF checkpoint wraps those under
        // `model.`. The loader reads the wrapped names, so restore the wrapper
        // before anything else looks at a key.
        let weights = if backbone.is_some() {
            restore_text_model_prefix(weights)
        } else {
            weights
        };

        // Reconstruct FP8 tensors before any other sanitization: the sidecars
        // are keyed off the original tensor names, and the pass replaces
        // `<name>.weight` with a packed plane plus `<name>.scales`.
        let weights = crate::models::requantize_fp8_weights(weights, fp8)?;

        let model = with_moe_weights(weights, &config, |weights| {
            tracing::info!("[Qwen3.5] Building model...");
            Self::from_weights_impl(weights, &config, backbone.is_some(), hadamard.as_ref())
        })?;

        tracing::info!("[Qwen3.5] Model loaded successfully");
        Ok((model, config))
    }

    pub fn from_weights(weights: &WeightMap, config: &Qwen35Config) -> Result<Self, String> {
        Self::from_weights_impl(weights, config, false, None)
    }

    /// [`Self::from_weights`] for a Prism Hadamard pack: stages `hadamard` so
    /// every packed projection and embedding claims its rotation while the
    /// model is built, then fails the load if any manifest path went unclaimed.
    pub(crate) fn from_weights_with_hadamard(
        weights: &WeightMap,
        config: &Qwen35Config,
        hadamard: Option<&mlxcel_core::hadamard::HadamardManifest>,
    ) -> Result<Self, String> {
        Self::from_weights_impl(weights, config, false, hadamard)
    }

    /// [`Self::from_weights`]; `allow_missing_head` accepts a head-free
    /// checkpoint with `tie_word_embeddings=false` (see
    /// [`Self::load_text_backbone`]). Every other caller keeps the strict
    /// "missing `lm_head.weight`" error.
    pub(crate) fn from_weights_impl(
        weights: &WeightMap,
        config: &Qwen35Config,
        allow_missing_head: bool,
        hadamard: Option<&mlxcel_core::hadamard::HadamardManifest>,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let qn_config = config.to_qwen3next_config();
        let yarn = config.yarn()?;

        // Stage the pack manifest for exactly this construction. The scope is
        // popped by `finish` below, or by `Drop` when any `?` returns early.
        let hadamard_scope = hadamard.map(mlxcel_core::hadamard::stage);

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let layer =
                Qwen35DecoderLayer::from_weights(weights, config, &qn_config, yarn.as_ref(), i)?;
            layers.push(layer);
        }

        let norm_weight = weights
            .get("model.norm.weight")
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| "Missing model.norm.weight".to_string())?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else if allow_missing_head && !weights.contains_key("lm_head.weight") {
            // An exported text backbone (MOSS-Image's conditioner) keeps the
            // language model and drops the vocabulary projection. Its caller
            // reads hidden states only; logits, if ever asked for, fall back to
            // the tied path.
            tracing::info!("[Qwen3.5] text backbone has no lm_head.weight; loading head-free");
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        let config_clone = config.clone();
        let execution_plan: Vec<usize> = (0..layers.len()).collect();
        let fa_visit = layers.iter().position(|layer| !layer.is_linear);
        let fallback: Vec<LayerState> = (0..config.num_hidden_layers)
            .map(|i| {
                if config.is_linear_layer(i) {
                    fresh_gated_delta_layer_state()
                } else {
                    LayerState::Kv(KVCache::new())
                }
            })
            .collect();

        if let Some(scope) = hadamard_scope {
            scope.finish()?;
        }

        Ok(Self {
            embed_tokens,
            layers,
            norm: RMSNorm::new(norm_weight, config.rms_norm_eps),
            lm_head,
            config: config_clone,
            execution_plan,
            fa_visit,
            looped: false,
            boundary: None,
            speculative_refusal: None,
            fallback: RefCell::new(fallback),
            mrope_state: MRopeState::new(),
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        })
    }

    /// Set MRoPE state for the legacy/non-server caller. Used by the CLI
    /// generate path and by the vision wrapper when a `SequenceId` is not
    /// (yet) available.
    pub fn set_mrope_state(&self, position_ids: UniquePtr<MlxArray>, rope_deltas: i32) {
        self.mrope_state.set_fallback(position_ids, rope_deltas);
    }

    /// Set MRoPE state for a specific server-side sequence so the cached
    /// per-sequence delta no longer leaks across requests.
    pub fn set_mrope_state_for_sequence(
        &self,
        seq_id: SequenceId,
        position_ids: UniquePtr<MlxArray>,
        rope_deltas: i32,
    ) {
        self.mrope_state
            .set_for_sequence(seq_id, position_ids, rope_deltas);
    }

    /// Drop a server sequence's MRoPE entry so the per-sequence map
    /// does not grow without bound across requests.
    pub fn release_mrope_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.release_sequence(seq_id);
    }

    /// Move whatever the fallback slot holds into the per-sequence map
    /// under `seq_id`. Called by the scheduler right after the vision
    /// wrapper's `get_input_embeddings` has populated the fallback slot,
    /// so subsequent decode steps for this sequence resolve the MRoPE
    /// state by id instead of by leaky scalar.
    pub fn bind_mrope_state_to_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.bind_fallback_to_sequence(seq_id);
    }

    /// Clear the fallback MRoPE state without binding it (admission abort
    /// after media preparation, issue #2625).
    pub fn clear_mrope_state(&self) {
        self.mrope_state.clear_fallback();
    }

    /// Remove and return the per-sequence MRoPE entry under `seq_id`
    /// without dropping the contained position-id tensor. Used by the
    /// server preemption path so the entry can survive an evict-and-
    /// reallocate cycle (follow-up).
    pub(crate) fn take_mrope_entry(
        &self,
        seq_id: SequenceId,
    ) -> Option<crate::models::qwen_mrope_state::MRopeEntry> {
        self.mrope_state.take_for_sequence(seq_id)
    }

    /// Re-install a previously taken MRoPE entry under a (possibly new)
    /// `seq_id`. Used to rebind state across preemption.
    pub(crate) fn install_mrope_entry(
        &self,
        seq_id: SequenceId,
        entry: crate::models::qwen_mrope_state::MRopeEntry,
    ) {
        self.mrope_state.bind_for_sequence(seq_id, entry);
    }

    /// Compute position_ids for decode steps using a per-row `rope_delta`.
    ///
    /// Returns `Some([3, batch, seq_len])` when `delta` is provided (VLM decode
    /// path), or `None` for text-only models where fast_rope handles positioning
    /// internally. makes this static so the caller passes the
    /// per-`SequenceId` delta resolved through `MRopeState::with_entry`.
    // Used by: forward_with_mrope_state
    fn compute_decode_position_ids_with_delta(
        delta: Option<i32>,
        batch: i32,
        seq_len: i32,
        cache_offset: i32,
    ) -> Option<UniquePtr<MlxArray>> {
        let delta = delta?;
        let offset = cache_offset + delta;
        let pos = mlxcel_core::arange_i32(offset, offset + seq_len, 1);
        let pos = mlxcel_core::reshape(&pos, &[1, seq_len]);
        let pos = mlxcel_core::broadcast_to(&pos, &[batch, seq_len]);
        let pos = mlxcel_core::expand_dims(&pos, 0);
        Some(mlxcel_core::broadcast_to(&pos, &[3, batch, seq_len]))
    }

    /// Get token embeddings (used by VLM wrapper)
    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// Forward pass with VLM support
    ///
    /// Position IDs handling (for MRoPE VLM):
    /// - Prefill / chunked-prefill (stored position_ids cover this chunk): slice cached ids
    /// - Decode (cache_offset + seq_len beyond stored range, has rope_deltas): compute with offset
    /// - Text-only (no rope_deltas): position_ids = None, uses fast_rope
    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches(input_ids, input_embeddings, None)
    }

    /// Number of layer visits: the physical layer count for every Qwen 3.5
    /// checkpoint, the execution-plan length (56) for SenseNova-Loop. It is
    /// the length of every per-sequence cache vector.
    pub fn num_layers(&self) -> usize {
        self.execution_plan.len()
    }

    /// Set MRoPE on all full-attention layers.
    ///
    /// A layer built from a YaRN `rope_parameters` block
    /// ([`Qwen35Config::yarn`]) gets an MRoPE over the same table and
    /// attention factor its text rotation uses, so image and text positions
    /// rotate with one set of frequencies; `rope_theta` is already folded
    /// into that table.
    pub fn set_mrope(&mut self, mrope_section: Vec<i32>, rope_theta: f32, rope_dims: usize) {
        for layer in &mut self.layers {
            if let Qwen35AttentionVariant::FullAttention(ref mut attn) = layer.attention {
                let yarn = attn
                    .yarn_rope()
                    .map(|(freqs, attention_factor)| (yarn_inv_freq(freqs), attention_factor));
                attn.mrope = Some(match yarn {
                    Some((inv_freq, attention_factor)) => {
                        super::qwen3_vl::InterleavedMRoPE::with_inv_freq(
                            inv_freq,
                            mrope_section.clone(),
                            attention_factor,
                        )
                    }
                    None => super::qwen3_vl::InterleavedMRoPE::new(
                        rope_dims, // dim = rope_dims (MRoPE sections sum to dim/2)
                        rope_theta,
                        mrope_section.clone(),
                    ),
                });
            }
        }
    }

    /// Forward pass that captures DFlash-target hooks: per-layer hidden
    /// states at `capture_layer_ids` and per-GDN-layer rollback snapshots.
    ///
    /// This is the verify-pass hot path consumed by the DFlash drafter
    /// round loop (sub-12). It mirrors upstream
    /// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py (LanguageModel.__call__)
    /// when called with `capture_layer_ids` set, with two changes:
    ///   1. `return_hidden` is implied by `capture_layer_ids.is_some()` —
    ///      the upstream `return_hidden` flag is redundant on Qwen 3.5 since
    ///      the DFlash drafter always wants a *specific* set of layer captures.
    ///   2. The returned `gdn_states` carries enough verify-pass tensor state
    ///      that [`Self::rollback_speculative_cache`] can later rewind both
    ///      KV (attention) caches and GDN (linear-attention) caches to the
    ///      accepted position.
    ///
    /// Apple Silicon precision (`docs/apple-silicon-precision.md`):
    /// captured hidden tensors keep the verify-pass dtype (bf16/f16); GDN
    /// snapshot tensors keep their per-field dtype. Do not promote to f32.
    ///
    /// Used by: DFlash drafter round loop (sub-12).
    pub fn forward_speculative<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        capture_layer_ids: &[usize],
    ) -> VerifyOutput {
        self.forward_speculative_inner(input_ids, caches, capture_layer_ids, None)
    }

    /// Per-row variant of [`Self::forward_speculative`] for a ragged batched
    /// verify round (issue #2442).
    ///
    /// `row_valid_ends[r]` is row `r`'s contiguous valid cache prefix length;
    /// rows below the shared physical offset rotate and attend at their own
    /// logical positions and skip their stale gap. With every row at the
    /// shared offset this is byte-identical to [`Self::forward_speculative`].
    pub(crate) fn forward_speculative_rows<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        capture_layer_ids: &[usize],
        row_valid_ends: &[i32],
    ) -> VerifyOutput {
        self.forward_speculative_inner(input_ids, caches, capture_layer_ids, Some(row_valid_ends))
    }

    fn forward_speculative_inner<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
        capture_layer_ids: &[usize],
        row_valid_ends: Option<&[i32]>,
    ) -> VerifyOutput {
        self.refuse_looped_execution("forward_speculative");
        let mut taps = VisitTaps::new(capture_layer_ids);
        let (h, gdn_states) = self.verify_visits(input_ids, caches, &mut taps, row_valid_ends);
        VerifyOutput {
            logits: self.project(&h),
            hidden_states: self.taps_or_zeros(taps, &h),
            gdn_states,
        }
    }

    /// Prefill `input_ids` through the **standard batched-attention** forward
    /// while capturing the per-layer hidden states a DFlash drafter is seeded
    /// from (issue #1935).
    ///
    /// This is deliberately NOT [`Self::forward_speculative`], for the reason
    /// [`Self::forward_prefill_with_last_hidden`] already states for the MTP
    /// path: `forward_speculative` sends every full-attention layer through
    /// `attend_per_position`, which is byte-aligned with single-token *decode*
    /// and is not the *prefill* computation classic decode runs. The classic
    /// path samples its first token from the batched causal prefill logits and
    /// carries that prefill's KV and gated-delta state into every token after
    /// it, so a burst that prefills the per-position way starts from a
    /// different state and its greedy output drifts away from classic decode
    /// within a few tokens, at every verify width alike. Measured on GB10 with
    /// `qwen3.5-4b-4bit`: the two prefills' last-row logits differ in 173206 of
    /// 496640 bytes and the served completions part company at generated token
    /// 9. The MTP path took this fix; the DFlash path did not, which is what
    /// issue #1935 reported.
    ///
    /// GDN rollback snapshots are deliberately not captured: a prefill is never
    /// rolled back, and they are prompt-sized rather than block-sized, which is
    /// the memory argument `SpeculativeTarget::prefill_forward_with_capture_layers`
    /// exists for. The returned `gdn_states` is therefore empty, and
    /// `rollback_partial` must never be called against this output.
    ///
    /// It runs [`Self::hidden_from_embeddings`], the loop of the classic
    /// prefill; the capture is the only addition.
    ///
    /// Used by: `SpeculativeTarget::prefill_forward_with_capture_layers` for
    /// `Qwen35Model` and `Qwen35VLModel`, which is the DFlash burst's first
    /// call on both the B = 1 and B > 1 arms.
    pub fn forward_prefill_with_capture_layers(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen3NextCache],
        capture_layer_ids: &[usize],
    ) -> VerifyOutput {
        #[cfg(test)]
        crate::models::prefill_test_support::record_prefill_forward(
            mlxcel_core::array_shape(input_ids)[1] as usize,
        );
        self.refuse_looped_execution("forward_prefill_with_capture_layers");
        let mut taps = VisitTaps::new(capture_layer_ids);
        let h = self.embed_tokens.forward(input_ids);
        let h = self.hidden_from_embeddings(h, caches, None, RowSelection::All, Some(&mut taps));
        VerifyOutput {
            logits: self.project(&h),
            hidden_states: self.taps_or_zeros(taps, &h),
            gdn_states: Vec::new(),
        }
    }

    /// Rewind both KV (attention) and GDN (linear-attention) caches to the
    /// position of the last accepted token after a DFlash verify-pass block.
    ///
    /// Mirrors upstream
    /// https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_5/language.py (LanguageModel.rollback_speculative_cache)
    /// Returns `max(accepted)`.
    ///
    /// Arguments:
    ///   * `caches` — the per-layer cache slice the verify pass just mutated.
    ///   * `gdn_states` — the `gdn_states` field of [`VerifyOutput`] from the
    ///     SAME verify pass. Ordered by linear-attention layer index.
    ///   * `accepted` — per-row accepted count `a_i` (i.e. the prefix
    ///     `[0..a_i]` is kept). For `B == 1` this is a single-element slice.
    ///     For `B > 1` the entries may be ragged (issue #2442), in which case
    ///     [`Self::rollback_speculative_cache_rows`] also needs each row's
    ///     pre-round valid end.
    ///   * `block_size` — the verify-block length (typically the drafter's
    ///     `block_size` config). Used to compute the trim amount.
    ///
    /// Uniform acceptance (issues #2353, #2442): when every row accepted the
    /// same count and every row's prefix ended at the shared physical offset,
    /// the rollback trims by `block_size - (accepted + 1)` and replays one
    /// uniform GDN prefix. A ragged accept cannot be represented that way: a
    /// zero key still scores `q . 0 = 0` and takes `exp(0)` weight in the
    /// softmax. [`Self::rollback_speculative_cache_rows`] instead compacts
    /// every row's accepted block back to its own logical end, so each row's
    /// cache content is again a contiguous prefix, and replays each row's GDN
    /// state over that row's own prefix.
    ///
    /// Apple Silicon precision (`docs/apple-silicon-precision.md`):
    /// GDN replay re-uses the captured `q/k/v/a/b` and `init_state` tensors
    /// at their original dtype (bf16/f16/float32 as captured). Do not promote
    /// to f32 — the drafter's reference forward stays in the activation dtype.
    ///
    /// Used by: DFlash drafter round loop (sub-12), and the B = 1 path of the
    /// per-row round loop.
    pub fn rollback_speculative_cache<C: HybridLayerCache>(
        &self,
        caches: &mut [C],
        gdn_states: &[GdnRollbackSnapshot],
        accepted: &[i32],
        block_size: i32,
    ) -> i32 {
        self.rollback_speculative_cache_rows(caches, gdn_states, accepted, None, block_size)
    }

    /// Ragged-aware rollback (issue #2442).
    ///
    /// `row_valid_ends_pre[r]` is row `r`'s contiguous valid prefix length
    /// before the verify block. When it is absent every row is assumed to have
    /// ended at the shared physical offset (the uniform and B = 1 contracts).
    /// Returns `max(accepted)`.
    pub(crate) fn rollback_speculative_cache_rows<C: HybridLayerCache>(
        &self,
        caches: &mut [C],
        gdn_states: &[GdnRollbackSnapshot],
        accepted: &[i32],
        row_valid_ends_pre: Option<&[i32]>,
        block_size: i32,
    ) -> i32 {
        self.refuse_looped_execution("rollback_speculative_cache");
        if accepted.is_empty() {
            return 0;
        }
        let offset = caches
            .iter_mut()
            .find_map(|cache| cache.as_attention_mut().map(|kv| kv.offset))
            .or_else(|| caches.first().map(HybridLayerCache::layer_offset))
            .unwrap_or(0);
        let o_pre = offset - block_size;
        let ve_pre: Vec<i32> = match row_valid_ends_pre {
            Some(ends) => {
                assert_eq!(
                    ends.len(),
                    accepted.len(),
                    "rollback_speculative_cache_rows: one valid end per accepted row"
                );
                ends.to_vec()
            }
            None => vec![o_pre; accepted.len()],
        };
        let uniform =
            accepted.iter().all(|&a| a == accepted[0]) && ve_pre.iter().all(|&ve| ve == o_pre);

        let max_a = accepted[0];
        let n = max_a + 1;
        let trim = block_size - n;

        if !uniform {
            let o_post = ve_pre
                .iter()
                .zip(accepted)
                .map(|(&ve, &a)| ve + a + 1)
                .max()
                .expect("non-empty accepted");
            for cache in caches.iter_mut() {
                if let Some(kv) = cache.as_attention_mut() {
                    compact_attention_rows(kv, &ve_pre, accepted, o_pre, o_post);
                    let roll_back = o_pre + block_size - o_post;
                    if roll_back > 0 {
                        kv.trim(roll_back);
                    }
                }
            }
            self.replay_gdn_rows(caches, gdn_states, accepted, o_post);
            return accepted.iter().copied().max().unwrap_or(0);
        }

        // Attention caches: trim by `trim`, the same in every row.
        for cache in caches.iter_mut() {
            if let Some(kv) = cache.as_attention_mut()
                && trim > 0
            {
                kv.trim(trim);
            }
        }

        let mut snapshot_iter = gdn_states.iter();
        for (layer_idx, (cache, layer)) in caches.iter_mut().zip(self.visit_layers()).enumerate() {
            let layer = match &layer.attention {
                Qwen35AttentionVariant::Linear(linear) => linear,
                _ => continue,
            };
            cache.with_gated_delta_mut(|linear_cache| {
                let Some(snap) = snapshot_iter.next() else {
                    return;
                };
                // Sanity check: the snapshot must come from this layer.
                debug_assert_eq!(snap.layer_idx, layer_idx);

                // Re-run gated_delta_update with the first n tokens. We always
                // pass `mask = None`: mlxcel's verify-pass does not maintain an
                // SSM mask, mirroring `forward_hidden_internal`. (The upstream
                // batched-replay mask is also a no-op when `accepted` is uniform.)
                let q_n = mlxcel_core::slice(
                    &snap.q,
                    &[0, 0, 0, 0],
                    &[
                        mlxcel_core::array_shape(&snap.q)[0],
                        n,
                        mlxcel_core::array_shape(&snap.q)[2],
                        mlxcel_core::array_shape(&snap.q)[3],
                    ],
                );
                let k_n = mlxcel_core::slice(
                    &snap.k,
                    &[0, 0, 0, 0],
                    &[
                        mlxcel_core::array_shape(&snap.k)[0],
                        n,
                        mlxcel_core::array_shape(&snap.k)[2],
                        mlxcel_core::array_shape(&snap.k)[3],
                    ],
                );
                let v_n = mlxcel_core::slice(
                    &snap.v,
                    &[0, 0, 0, 0],
                    &[
                        mlxcel_core::array_shape(&snap.v)[0],
                        n,
                        mlxcel_core::array_shape(&snap.v)[2],
                        mlxcel_core::array_shape(&snap.v)[3],
                    ],
                );
                let a_n = mlxcel_core::slice(
                    &snap.a,
                    &[0, 0, 0],
                    &[
                        mlxcel_core::array_shape(&snap.a)[0],
                        n,
                        mlxcel_core::array_shape(&snap.a)[2],
                    ],
                );
                let b_n = mlxcel_core::slice(
                    &snap.b,
                    &[0, 0, 0],
                    &[
                        mlxcel_core::array_shape(&snap.b)[0],
                        n,
                        mlxcel_core::array_shape(&snap.b)[2],
                    ],
                );

                // Chain-parity replay (issue #1165): the replayed prefix state
                // must equal the state a classic decode chain would hold after
                // the accepted tokens, so the replay uses the same per-step
                // rounding kernel as the verify pass that captured the block.
                let (_y, replayed_state) = gated_delta_update_chain_parity_with_options(
                    &q_n,
                    &k_n,
                    &v_n,
                    &a_n,
                    &b_n,
                    &layer.a_log,
                    &layer.dt_bias,
                    snap.init_state.as_deref(),
                    None,
                    layer.delta_options(),
                );

                linear_cache.state_cache = Some(replayed_state);

                // Recover conv_state from the captured conv_input:
                // cache = conv_input[:, a+1 : a+K]  (K = conv_kernel_size), one
                // window for every row because the accept is uniform. The window
                // length is `kernel - 1`, the same contract
                // `forward_hidden_internal_with_capture` maintains.
                let k_kernel = layer.conv_kernel_size as i32;
                let conv_shape = mlxcel_core::array_shape(&snap.conv_input);
                let conv_dim = conv_shape[2];
                let window = mlxcel_core::slice(
                    &snap.conv_input,
                    &[0, n, 0],
                    &[conv_shape[0], n + k_kernel - 1, conv_dim],
                );
                linear_cache.conv_state = Some(mlxcel_core::contiguous(&window, false));

                // Roll the linear cache offset back by `trim` so subsequent decode
                // steps see the cache at the accepted position.
                if trim > 0 {
                    linear_cache.offset -= trim;
                }
            });
        }

        max_a
    }

    /// Replay every linear-attention layer's GDN state over each row's own
    /// accepted prefix (issue #2442).
    ///
    /// The conv and recurrent states are per-row already, but their valid
    /// lengths are not: one batched replay over `max(accepted)` would advance
    /// a short row through positions it rejected. Each row is therefore
    /// sliced and replayed with the chain-parity kernel at its own length, and
    /// the results are stacked back into the `[B, ...]` cache tensors.
    fn replay_gdn_rows<C: HybridLayerCache>(
        &self,
        caches: &mut [C],
        gdn_states: &[GdnRollbackSnapshot],
        accepted: &[i32],
        o_post: i32,
    ) {
        let mut snapshot_iter = gdn_states.iter();
        for (layer_idx, (cache, layer)) in caches.iter_mut().zip(self.visit_layers()).enumerate() {
            let layer = match &layer.attention {
                Qwen35AttentionVariant::Linear(linear) => linear,
                _ => continue,
            };
            cache.with_gated_delta_mut(|linear_cache| {
                let Some(snap) = snapshot_iter.next() else {
                    return;
                };
                debug_assert_eq!(snap.layer_idx, layer_idx);
                let k_kernel = layer.conv_kernel_size as i32;
                let q_shape = mlxcel_core::array_shape(&snap.q);
                let v_shape = mlxcel_core::array_shape(&snap.v);
                let a_shape = mlxcel_core::array_shape(&snap.a);
                let conv_shape = mlxcel_core::array_shape(&snap.conv_input);
                let conv_dim = conv_shape[2];

                let mut state_acc: Option<UniquePtr<MlxArray>> = None;
                let mut conv_acc: Option<UniquePtr<MlxArray>> = None;
                for (r, &a) in accepted.iter().enumerate() {
                    let n = a + 1;
                    let bi = r as i32;
                    let q_n = mlxcel_core::slice(
                        &snap.q,
                        &[bi, 0, 0, 0],
                        &[bi + 1, n, q_shape[2], q_shape[3]],
                    );
                    let k_n = mlxcel_core::slice(
                        &snap.k,
                        &[bi, 0, 0, 0],
                        &[bi + 1, n, q_shape[2], q_shape[3]],
                    );
                    let v_n = mlxcel_core::slice(
                        &snap.v,
                        &[bi, 0, 0, 0],
                        &[bi + 1, n, v_shape[2], v_shape[3]],
                    );
                    let a_n = mlxcel_core::slice(&snap.a, &[bi, 0, 0], &[bi + 1, n, a_shape[2]]);
                    let b_n = mlxcel_core::slice(&snap.b, &[bi, 0, 0], &[bi + 1, n, a_shape[2]]);
                    let init_row = snap.init_state.as_ref().map(|state| {
                        let s = mlxcel_core::array_shape(state);
                        mlxcel_core::copy(&mlxcel_core::slice(
                            state,
                            &[bi, 0, 0, 0],
                            &[bi + 1, s[1], s[2], s[3]],
                        ))
                    });
                    let (_y, state_row) = gated_delta_update_chain_parity_with_options(
                        &q_n,
                        &k_n,
                        &v_n,
                        &a_n,
                        &b_n,
                        &layer.a_log,
                        &layer.dt_bias,
                        init_row.as_deref(),
                        None,
                        layer.delta_options(),
                    );
                    state_acc = Some(match state_acc {
                        None => state_row,
                        Some(prev) => mlxcel_core::concatenate(&prev, &state_row, 0),
                    });

                    let conv_row = mlxcel_core::contiguous(
                        &mlxcel_core::slice(
                            &snap.conv_input,
                            &[bi, n, 0],
                            &[bi + 1, n + k_kernel - 1, conv_dim],
                        ),
                        false,
                    );
                    conv_acc = Some(match conv_acc {
                        None => conv_row,
                        Some(prev) => mlxcel_core::concatenate(&prev, &conv_row, 0),
                    });
                }
                linear_cache.state_cache = state_acc;
                linear_cache.conv_state = conv_acc;
                linear_cache.offset = o_post;
            });
        }
    }

    // === Sequence-routed speculative hooks (MTP target adapter) ============
    //
    // The MtpTarget trait is `&self`-only with no cache parameter. These
    // wrappers route the caller-owned-slice speculative hooks above over one
    // sequence's caches: the layer state the scheduler's pool holds, which
    // the adapter carries for the tick, or the fallback slot (`None`), so the
    // MTP adapter
    // (`crate::models::qwen3_5_mtp_target`) stays a stateless view over the
    // model — the shape the tick-cooperative slice path requires (it
    // reconstructs the adapter every scheduler tick).

    /// Prefill `input_ids` through the standard batched-attention forward
    /// while also returning the last decoder layer's **pre-final-norm**
    /// hidden for every position.
    ///
    /// This is deliberately NOT [`Self::forward_speculative`]: that path runs
    /// the per-position target-verify attention (`attend_per_position`),
    /// which is byte-aligned with single-token *decode* but is O(seq_len)
    /// attention dispatches and does not match the classic *prefill*
    /// numerics. The classic path's first token is sampled from the batched
    /// causal prefill logits, so MTP's first bonus must come from the same
    /// computation to stay byte-identical — upstream's MTP prefill likewise
    /// runs the plain forward (`capture_layer_ids=None`, so
    /// `target_verify=False`). GDN rollback snapshots are not captured: a
    /// prefill needs no rollback, and holding every linear layer's
    /// full-prompt q/k/v tensors alive simultaneously would balloon memory.
    ///
    /// Keep the loop in lockstep with [`Self::forward_internal`] (mask
    /// construction, layer dispatch, final norm, LM head).
    ///
    /// Used by: `Qwen35MtpTargetAdapter::prefill_and_seed`.
    /// Public test seam: out-of-crate diagnostics (the chain-parity /
    /// verify-cost tests in `tests/`) time this batched-attention path
    /// against `forward_speculative`'s per-position verify path. Not for
    /// production callers outside this module — use the sequence-routed
    /// wrappers.
    #[doc(hidden)]
    pub fn forward_prefill_with_last_hidden<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let h = self.prefill_last_hidden(input_ids, caches);
        let normed = self.norm.forward(&h);
        (self.project(&normed), h)
    }

    /// The layers of [`Self::forward_prefill_with_last_hidden`], without the
    /// final norm and the head.
    fn prefill_last_hidden<C: HybridLayerCache>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [C],
    ) -> UniquePtr<MlxArray> {
        self.refuse_looped_execution("forward_prefill_with_last_hidden");
        let h = self.embed_tokens.forward(input_ids);

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        let fa_mask = if seq_len > 1 {
            let offset = self.fa_offset(caches, HybridLayerCache::layer_offset);
            full_attention_geometry(&self.layers).and_then(|attention| {
                let dtype = mlxcel_core::array_dtype(&h);
                prefill_causal_mask(seq_len, offset, shape[0], attention, dtype)
            })
        } else {
            None
        };

        let start = self.fa_offset(caches, HybridLayerCache::layer_offset);
        self.run_visits(
            h,
            caches.len(),
            || vec![start],
            |visit, layer, h| {
                let mask = if layer.is_linear {
                    None
                } else {
                    fa_mask.as_deref()
                };
                layer.forward(h, mask, &mut caches[visit], None)
            },
        )
    }

    /// Apply the final RMSNorm to a captured pre-norm hidden block.
    ///
    /// The MTP drafter consumes the target's **post-final-norm** hidden:
    /// upstream's `return_hidden` appends the model output (`self.model(...)`
    /// ends in `self.norm(h)`), and the Qwen 3.5 family has no
    /// `speculative_draft_hidden` hook to do this in the round loop. The
    /// hidden captured by [`Self::forward_speculative`] /
    /// [`Self::forward_prefill_with_last_hidden`] is pre-norm, so the MTP
    /// adapter normalizes it here before handing it to the drafter.
    ///
    /// Used by: `Qwen35MtpTargetAdapter`.
    pub(crate) fn apply_final_norm(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.norm.forward(hidden)
    }

    /// Sequence-routed [`Self::forward_prefill_with_last_hidden`] that
    /// projects the last position alone, as classic prefill does
    /// ([`Self::forward_internal_at`]): `[batch, 1, vocab]` logits. The width
    /// of the head's product moves their last bits, so projecting every row
    /// and slicing would not give classic's first-token logits (issue #4377).
    ///
    /// Used by: `Qwen35MtpTargetAdapter::prefill_and_seed`.
    pub(crate) fn forward_prefill_with_last_hidden_for_sequence(
        &self,
        input_ids: &MlxArray,
        state: Option<&mut [LayerState]>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.with_sequence_caches(state, |caches| {
            let h = self.prefill_last_hidden(input_ids, caches);
            let last = mlxcel_core::array_shape(&h)[1] as usize - 1;
            let row = mlxcel_core::generate::logits_at_position(&h, last);
            (self.project(&self.norm.forward(&row)), h)
        })
    }

    /// Post-final-norm hidden states of one standalone prompt, with no LM head.
    ///
    /// The MOSS-Image prompt conditioner consumes `Qwen3_5Model`'s
    /// `last_hidden_state`, which is the final block output after the model's
    /// RMSNorm. Reusing [`Self::forward_prefill_with_last_hidden`] would also
    /// project the full `[B, L, vocab]` logits (about 2 GB at 4096 tokens)
    /// for a result nobody reads, so this runs the same loop and stops at the
    /// norm.
    ///
    /// Every call runs on fresh caches: each prompt is encoded from position 0
    /// and leaves no state behind, so the positive and negative prompts of one
    /// request (and consecutive requests) cannot see each other's tokens.
    ///
    /// Rows of a `[B, L]` batch are independent and causal, so a right-padded
    /// batch reads the same hidden at each row's last real position as a
    /// one-row call would (the Decider-2b scorer relies on this).
    ///
    /// Used by: `imagegen::moss_image::text_encoder::TextEncoder`,
    /// `decision::decider2::Decider2Model`.
    pub(crate) fn forward_prefill_hidden(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        let mut caches = self.make_internal_caches();
        self.prefill_hidden(input_ids, &mut caches)
    }

    /// The body of [`Self::forward_prefill_hidden`]: the token embedding,
    /// then [`Self::hidden_from_embeddings`].
    fn prefill_hidden(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen3NextCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        self.hidden_from_embeddings(h, caches, None, RowSelection::All, None)
    }

    /// Post-final-norm hidden states of one standalone `inputs_embeds`
    /// forward, with no LM head, honoring the stored MRoPE state.
    ///
    /// `inputs_embeds` is `[B, L, hidden]`, typically the output of
    /// `Qwen35VLModel::get_input_embeddings`, which stores the request's
    /// MRoPE `position_ids` and `rope_deltas` in the fallback slot. Positions
    /// resolve exactly as a generation prefill resolves them
    /// ([`mrope_position_source`] at cache offset 0); with nothing stored
    /// (a text-only request) the positions are `0..L` on all three MRoPE
    /// axes and still go through the MRoPE path, as upstream's
    /// `get_rope_index` hands them to the layers (the cache-offset rope path
    /// is the same function but rounds differently in bf16). The fallback
    /// slot is cleared before returning, so one request's positions never
    /// reach the next.
    ///
    /// Runs on fresh caches, like [`Self::forward_prefill_hidden`].
    ///
    /// Used by: `decision::clef::ClefModel` (the Clef joint schema head reads
    /// the backbone's post-norm hidden over the whole sequence).
    pub(crate) fn forward_final_hidden_with_embeddings(
        &self,
        inputs_embeds: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(inputs_embeds);
        let (batch, seq_len) = (shape[0], shape[1]);
        let position_ids = self.mrope_state.with_entry(None, |entry| {
            let stored_shape = entry
                .position_ids
                .as_ref()
                .map(|stored| mlxcel_core::array_shape(stored));
            match mrope_position_source(stored_shape.as_deref(), batch, seq_len, 0) {
                MRopePositionSource::SliceStored { start, end } => {
                    match (entry.position_ids.as_ref(), stored_shape.as_ref()) {
                        (Some(stored), Some(shape)) => Some(mlxcel_core::slice(
                            stored,
                            &[0, 0, start],
                            &[shape[0], shape[1], end],
                        )),
                        _ => None,
                    }
                }
                // Nothing stored (text only): MRoPE positions `0..L` on every
                // axis, as upstream's `get_rope_index` gives text tokens.
                MRopePositionSource::Recompute => Self::compute_decode_position_ids_with_delta(
                    Some(entry.rope_deltas.unwrap_or(0)),
                    batch,
                    seq_len,
                    0,
                ),
            }
        });
        self.mrope_state.clear_fallback();
        let mut caches = self.make_internal_caches();
        self.hidden_from_embeddings(
            mlxcel_core::copy(inputs_embeds),
            &mut caches,
            position_ids.as_deref(),
            RowSelection::All,
            None,
        )
    }

    /// The layer loop and final norm behind the cached forward and every
    /// hidden-state entry point. It starts from embeddings rather than ids so
    /// an entry point that splices its own `inputs_embeds` (with explicit
    /// `position_ids`, such as MRoPE positions) shares this loop instead of
    /// copying it; with `None` the layers derive positions from the cache
    /// offset. `rows` selects the positions to keep; the final norm is per
    /// position, so selecting before it gives the same rows. `taps` records what
    /// chosen visits return, for every position, and changes nothing else.
    ///
    /// Used by: [`Self::hidden_at`] (text and VLM forwards, ACE-Music's
    /// vocabulary subset heads), [`Self::prefill_hidden`] (MOSS-Image,
    /// Decider-2b), [`Self::forward_final_hidden_with_embeddings`] (Clef) and
    /// [`Self::forward_prefill_with_capture_layers`] (DFlash).
    fn hidden_from_embeddings<C: HybridLayerCache>(
        &self,
        h: UniquePtr<MlxArray>,
        caches: &mut [C],
        position_ids: Option<&MlxArray>,
        rows: RowSelection<'_>,
        mut taps: Option<&mut VisitTaps<'_>>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Create masks. A single-row prefill leaves causality to MLX's causal
        // mode (`prefill_causal_mask`, #3051), which the full-attention layer
        // takes for a mask-less multi-token forward.
        let fa_mask = if seq_len > 1 {
            let offset = self.fa_offset(caches, HybridLayerCache::layer_offset);
            full_attention_geometry(&self.layers).and_then(|attention| {
                let dtype = mlxcel_core::array_dtype(&h);
                prefill_causal_mask(seq_len, offset, shape[0], attention, dtype)
            })
        } else {
            None
        };

        // SSM mask: for linear attention layers
        // None means all tokens are valid, which covers:
        // - Generation (L=1): single token always valid
        // - Full prefill (no prior cache): all tokens valid
        // The only case needing a non-None SSM mask is resuming prefill after
        // partial generation, which is rare and can be added later.

        let start = self.fa_offset(caches, HybridLayerCache::layer_offset);
        let h = self.run_visits(
            h,
            caches.len(),
            || vec![start],
            |visit, layer, h| {
                let mask = if layer.is_linear {
                    None
                } else {
                    fa_mask.as_deref()
                };
                let out = layer.forward(h, mask, &mut caches[visit], position_ids);
                if let Some(taps) = &mut taps {
                    taps.record(visit, &out);
                }
                out
            },
        );

        self.norm.forward(&select_rows(h, rows))
    }

    /// Sequence-routed [`Self::forward_speculative`].
    ///
    /// Used by: `Qwen35MtpTargetAdapter::verify_forward`.
    pub(crate) fn forward_speculative_for_sequence(
        &self,
        input_ids: &MlxArray,
        state: Option<&mut [LayerState]>,
        capture_layer_ids: &[usize],
    ) -> VerifyOutput {
        self.with_sequence_caches(state, |caches| {
            self.forward_speculative(input_ids, caches, capture_layer_ids)
        })
    }

    /// Sequence-routed [`Self::rollback_speculative_cache`].
    ///
    /// Used by: `Qwen35MtpTargetAdapter::verify_finalize`.
    pub(crate) fn rollback_speculative_cache_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
        gdn_states: &[GdnRollbackSnapshot],
        accepted: &[i32],
        block_size: i32,
    ) -> i32 {
        self.with_sequence_caches(state, |caches| {
            self.rollback_speculative_cache(caches, gdn_states, accepted, block_size)
        })
    }

    /// Absolute offset of the sequence's first attention-layer KV cache
    /// (the value upstream reads as `prompt_cache[0].offset` when rebinding
    /// the drafter after a rollback).
    ///
    /// Used by: `Qwen35MtpTargetAdapter::{prefill_and_seed, verify_finalize}`.
    pub(crate) fn speculative_cache_offset_for_sequence(
        &self,
        state: Option<&mut [LayerState]>,
    ) -> i32 {
        match state {
            Some(state) => state
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .unwrap_or(0),
            None => self
                .fallback
                .borrow()
                .iter()
                .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
                .unwrap_or(0),
        }
    }
}

/// DFlash speculative-decoding target adapter for the Qwen 3.5 text
/// model.
///
/// Bridges `Qwen35Model::forward_speculative` /
/// `Qwen35Model::rollback_speculative_cache` to the
/// drafter-side [`mlxcel_core::drafter::dflash::SpeculativeTarget`]
/// trait. This is what lets the
/// `DFlashGenerator` round loop call into the binary's concrete model
/// type without mlxcel-core having to name `Qwen3NextCache` /
/// `VerifyOutput` / `GdnRollbackSnapshot`.
///
/// The associated types are exactly the binary-side concrete types the
/// verify pass produces; the trait's hooks delegate to the existing
/// instance methods on `Qwen35Model` without any extra allocation or
/// state.
///
/// Used by: DFlash B=1 round loop; future B>1 round loop
/// will provide a peer impl with batched accept slices.
impl mlxcel_core::drafter::dflash::SpeculativeTarget for Qwen35Model {
    type Cache = super::qwen3_next::Qwen3NextCache;
    type VerifyOut = VerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        // The target itself does not own the capture layer ids — the
        // drafter does (`DFlashConfig::target_layer_ids`). The round
        // loop reads this only as documentation; the actual
        // `forward_speculative` call passes its own slice through.
        //
        // We return an empty slice here as a sentinel: callers that
        // need the real value pull it from the drafter side. The
        // round-loop driver never reads this method on the hot path
        // (it passes `capture_layer_ids` to `forward_speculative`
        // directly), but keeping the trait method here means a future
        // configuration plumbing change can attach the real list to
        // the model without breaking the contract.
        &[]
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        self.forward_speculative(
            verify_input,
            caches,
            mlxcel_core::drafter::dflash::config::DEFAULT_TARGET_LAYER_IDS,
        )
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        let capture_layer_ids = if capture_layer_ids.is_empty() {
            // Backwards-compatible default for older tests/callers that still
            // invoke `verify_forward` semantics directly.
            mlxcel_core::drafter::dflash::config::DEFAULT_TARGET_LAYER_IDS
        } else {
            capture_layer_ids
        };
        self.forward_speculative(verify_input, caches, capture_layer_ids)
    }

    /// The burst's prompt prefill, which is NOT a verify block and must not
    /// be computed like one (issue #1935).
    ///
    /// The trait default routes here to `verify_forward_with_capture_layers`,
    /// which sends every full-attention layer through `attend_per_position`.
    /// That is right for a verify block, whose rows have to match what
    /// single-token decode would produce, and wrong for the prompt, which
    /// classic decode runs as one batched causal attention. Prefilling the
    /// per-position way leaves the burst holding different KV and gated-delta
    /// state than classic decode, and its greedy output then drifts at every
    /// verify width alike. See
    /// [`Qwen35Model::forward_prefill_with_capture_layers`].
    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        let capture_layer_ids = if capture_layer_ids.is_empty() {
            mlxcel_core::drafter::dflash::config::DEFAULT_TARGET_LAYER_IDS
        } else {
            capture_layer_ids
        };
        self.forward_prefill_with_capture_layers(verify_input, caches, capture_layer_ids)
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    ) {
        // Delegates to the per-Qwen-3.5 rollback that combines KV
        // attention-cache trim with GDN linear-attention state replay.
        // For B = 1 the accepted slice is a single-element view; the
        // batched B > 1 path uses `rollback_partial_batched`.
        let _ = self.rollback_speculative_cache(
            caches,
            &verify_out.gdn_states,
            &[accepted],
            block_size,
        );
    }

    fn rollback_partial_batched(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: &[i32],
        block_size: i32,
    ) {
        // Uniform batched rollback (issue #2353). The per-row arm (issue
        // #2442) comes through `rollback_partial_batched_rows` below instead.
        //
        // Apple Silicon precision (`docs/apple-silicon-precision.md`):
        // the GDN replay tensors keep their captured dtype (bf16/f16
        // activations + float32 init_state); no f32 promotion.
        let _ =
            self.rollback_speculative_cache(caches, &verify_out.gdn_states, accepted, block_size);
    }

    /// Qwen 3.5 can commit per-row accepts (issue #2442): its attention KV is
    /// compacted per row and its GDN state replayed per row.
    fn supports_per_row_accepts(&self) -> bool {
        true
    }

    /// The per-row rollback compacts dense Fp16 attention caches. A quantized
    /// or paged KV mode keeps its own sidecars and head trim, so such a burst
    /// stays on the uniform clamp rather than corrupting the cache.
    fn row_layout_supported(&self, caches: &[Self::Cache]) -> bool {
        caches.iter().all(|cache| match cache {
            Qwen3NextCache::Attention(kv) => {
                kv.mode == KVCacheMode::Fp16
                    && !kv.is_paged_backed()
                    && kv.offset - kv.live_len() == 0
            }
            Qwen3NextCache::Linear(_) => true,
        })
    }

    fn batch_cache_offset(caches: &[Self::Cache]) -> i32 {
        caches
            .iter()
            .find_map(|cache| match cache {
                Qwen3NextCache::Attention(kv) => Some(kv.offset),
                Qwen3NextCache::Linear(_) => None,
            })
            .unwrap_or(0)
    }

    fn verify_forward_with_row_layout(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        row_valid_ends: &[i32],
    ) -> Self::VerifyOut {
        let capture_layer_ids = if capture_layer_ids.is_empty() {
            mlxcel_core::drafter::dflash::config::DEFAULT_TARGET_LAYER_IDS
        } else {
            capture_layer_ids
        };
        self.forward_speculative_rows(verify_input, caches, capture_layer_ids, row_valid_ends)
    }

    fn rollback_partial_batched_rows(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: &[i32],
        row_valid_ends_pre: &[i32],
        block_size: i32,
    ) {
        let _ = self.rollback_speculative_cache_rows(
            caches,
            &verify_out.gdn_states,
            accepted,
            Some(row_valid_ends_pre),
            block_size,
        );
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        // Upstream: `hidden = mx.concatenate(verify_out.hidden_states, axis=-1)`.
        // The captured hidden states each have shape `[1, bs, hidden_size]`;
        // concatenating along axis -1 (the feature axis) yields
        // `[1, bs, num_capture_layers * hidden_size]`.
        debug_assert!(
            !verify_out.hidden_states.is_empty(),
            "DFlash verify output must carry at least one captured hidden layer"
        );
        // `mlxcel_core::concatenate` takes two refs at a time; fold
        // over the captured-hidden vector along the feature axis.
        let mut acc = mlxcel_core::copy(verify_out.hidden_states[0].as_ref().unwrap());
        for slab in verify_out.hidden_states.iter().skip(1) {
            acc = concatenate(&acc, slab.as_ref().unwrap(), -1);
        }
        acc
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        verify_out
            .logits
            .as_ref()
            .expect("DFlash verify output must carry logits")
    }
}

/// Move each row's accepted verify block back to that row's own logical valid
/// end, restoring a contiguous `[0, valid_end)` prefix in a shared,
/// rectangular attention cache (issue #2442).
///
/// The block arrived at the shared physical offset `o_pre`; row `r` accepted
/// `accepted[r] + 1` of its positions, which move to
/// `[row_valid_ends_pre[r], row_valid_ends_pre[r] + accepted[r] + 1)`. The
/// vacated gap up to `o_post` (the maximum new valid end) is zeroed so a
/// maskless fallback cannot read stale keys. The caller trims the cache
/// offset to `o_post` afterwards.
///
/// The DFlash batched path only ever builds plain Fp16 caches, so there are
/// no quantization sidecars to move; a cache that is paged or head-trimmed is
/// a caller bug on this path and panics rather than silently corrupting.
///
/// Used by: [`Qwen35Model::rollback_speculative_cache_rows`].
pub(crate) fn compact_attention_rows(
    kv: &mut KVCache,
    row_valid_ends_pre: &[i32],
    accepted: &[i32],
    o_pre: i32,
    o_post: i32,
) {
    assert_eq!(
        row_valid_ends_pre.len(),
        accepted.len(),
        "compact_attention_rows: one valid end per accepted row"
    );
    assert_eq!(
        kv.mode,
        KVCacheMode::Fp16,
        "per-row DFlash rollback requires a plain Fp16 attention cache; got {:?}",
        kv.mode
    );
    assert!(
        !kv.is_paged_backed(),
        "per-row DFlash rollback requires a dense attention cache, not a paged one"
    );
    assert_eq!(
        kv.offset - kv.live_len(),
        0,
        "per-row DFlash rollback requires an uncompacted (non head-trimmed) cache"
    );
    let (Some(keys), Some(values)) = (kv.keys.as_ref(), kv.values.as_ref()) else {
        return;
    };
    let k_shape = mlxcel_core::array_shape(keys);
    let v_shape = mlxcel_core::array_shape(values);
    if k_shape[0] as usize != accepted.len() {
        return;
    }
    let k_dtype = mlxcel_core::array_dtype(keys);
    let v_dtype = mlxcel_core::array_dtype(values);

    let mut new_keys = mlxcel_core::copy(keys);
    let mut new_values = mlxcel_core::copy(values);
    for (r, (&ve, &a)) in row_valid_ends_pre.iter().zip(accepted).enumerate() {
        let n = a + 1;
        let bi = r as i32;
        if ve < o_pre {
            // Materialize the source before the update: `slice_update` may
            // donate the buffer, and an overlapping move would then read
            // already-overwritten rows.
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
    kv.keys = Some(new_keys);
    kv.values = Some(new_values);
}

pub(crate) struct Qwen35StageModel {
    filter: LayerFilter,
    embed_tokens: Option<UnifiedEmbedding>,
    layers: Vec<Qwen35DecoderLayer>,
    norm: Option<RMSNorm>,
    lm_head: Option<UnifiedLinear>,
}

impl Qwen35StageModel {
    pub(crate) fn load(
        model_dir: &Path,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        crate::models::ace_music_loop::refuse_plain_load(model_dir)?;
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let v: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        // A pipeline stage sees a subset of the layers, so a rotated pack's
        // manifest can never be fully claimed and the signs are not split per
        // stage. Reject rather than decode in the wrong basis.
        if mlxcel_core::hadamard::manifest_from_config(&v)?.is_some() {
            return Err(
                "prism_hadamard_qwen35 packs are not supported by pipeline-parallel stages"
                    .to_string(),
            );
        }

        let mut text_config_val = if let Some(tc) = v.get("text_config") {
            tc.clone()
        } else {
            v.clone()
        };
        if text_config_val.get("quantization").is_none() && v.get("quantization").is_some() {
            text_config_val
                .as_object_mut()
                .expect("Qwen3.5 text config must be a JSON object")
                .insert("quantization".to_string(), v["quantization"].clone());
        }
        let config: Qwen35Config = serde_json::from_value(text_config_val)
            .map_err(|e| format!("Failed to parse config: {}", e))?;
        config.validate_supported().map_err(|e| e.to_string())?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;
        // The sanitizer reads the conv1d layout off the whole map, so the stage
        // filter runs after it; the experts it would stack go first.
        drop_experts_outside_stage(&mut weights, filter);
        with_moe_weights(weights, &config, |weights| {
            let mut effective_filter = filter.clone();
            if config.tie_word_embeddings && filter.has_lm_head {
                effective_filter.has_embedding = true;
            }
            filter_weight_map(weights, &effective_filter);
            Self::from_filtered_weights(weights, &config, filter, stage_index)
        })
    }

    pub(crate) fn from_filtered_weights(
        weights: &WeightMap,
        config: &Qwen35Config,
        filter: &LayerFilter,
        stage_index: usize,
    ) -> Result<Self, String> {
        let group_size = config.group_size();
        let bits = config.bits();
        let qn_config = config.to_qwen3next_config();
        let yarn = config.yarn()?;

        let load_embeddings =
            filter.has_embedding || (config.tie_word_embeddings && filter.has_lm_head);
        let embed_tokens = if load_embeddings {
            Some(UnifiedEmbedding::from_weights(
                weights,
                "model.embed_tokens",
                group_size,
                bits,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            layers.push(Qwen35DecoderLayer::from_weights(
                weights,
                config,
                &qn_config,
                yarn.as_ref(),
                layer_idx,
            )?);
        }

        if layers.is_empty() {
            return Err(format!(
                "stage {} did not load any layers from range {}..{}",
                stage_index, filter.layer_range.start, filter.layer_range.end
            ));
        }

        let norm = if filter.has_lm_head {
            Some(RMSNorm::new(
                weights
                    .get("model.norm.weight")
                    .map(|w| mlxcel_core::copy(w))
                    .ok_or_else(|| "Missing model.norm.weight".to_string())?,
                config.rms_norm_eps,
            ))
        } else {
            None
        };

        let lm_head = if filter.has_lm_head && !config.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        Ok(Self {
            filter: filter.clone(),
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn make_caches(&self) -> Vec<Qwen3NextCache> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.is_linear {
                    Qwen3NextCache::Linear(GatedDeltaCache::new())
                } else {
                    Qwen3NextCache::Attention(KVCache::new())
                }
            })
            .collect()
    }

    pub(crate) fn execute_from_token_ids(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen3NextCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        let hidden = self
            .embed_tokens
            .as_ref()
            .ok_or_else(|| {
                "stage does not host embeddings; hidden-state input required".to_string()
            })?
            .forward(input_ids);
        self.execute_hidden(hidden, caches, last_pos)
    }

    pub(crate) fn execute_from_hidden_states(
        &self,
        hidden_states: UniquePtr<MlxArray>,
        caches: &mut [Qwen3NextCache],
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput, String> {
        if self.filter.has_embedding {
            return Err("entry stage expects token IDs, not hidden states".to_string());
        }
        self.execute_hidden(hidden_states, caches, last_pos)
    }

    /// `last_pos` asks the final stage to project only that hidden row through
    /// the norm and LM head (#3081); a non-final stage ignores it.
    fn execute_hidden(
        &self,
        mut hidden: UniquePtr<MlxArray>,
        caches: &mut [Qwen3NextCache],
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
        let seq_len = shape[1];
        let fa_mask = if seq_len > 1 {
            let offset = self
                .layers
                .iter()
                .zip(caches.iter())
                .find_map(|(layer, cache)| {
                    (!layer.is_linear).then_some(match cache {
                        Qwen3NextCache::Attention(kv) => kv.offset,
                        Qwen3NextCache::Linear(gd) => gd.offset,
                    })
                })
                .unwrap_or(0);
            full_attention_geometry(&self.layers).and_then(|attention| {
                let dtype = mlxcel_core::array_dtype(hidden.as_ref().unwrap());
                prefill_causal_mask(seq_len, offset, shape[0], attention, dtype)
            })
        } else {
            None
        };

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_linear {
                None
            } else {
                fa_mask.as_deref()
            };
            hidden = layer.forward(hidden.as_ref().unwrap(), mask, cache, None);
        }

        // Norm and head act per position, so slicing first yields the row the
        // full projection would have (#3081).
        let hidden = match (self.filter.has_lm_head, last_pos) {
            (true, Some(pos)) => {
                mlxcel_core::generate::logits_at_position(hidden.as_ref().unwrap(), pos)
            }
            _ => hidden,
        };
        let hidden = if let Some(norm) = &self.norm {
            norm.forward(hidden.as_ref().unwrap())
        } else {
            hidden
        };

        if self.filter.has_lm_head {
            let logits = if let Some(lm_head) = &self.lm_head {
                lm_head.forward(&hidden)
            } else {
                self.embed_tokens
                    .as_ref()
                    .ok_or_else(|| {
                        "final tied-word-embedding stage missing embeddings".to_string()
                    })?
                    .as_linear(&hidden)
            };
            Ok(StageExecutionOutput::Logits(logits))
        } else {
            Ok(StageExecutionOutput::HiddenStates(hidden))
        }
    }
}

// Weight Sanitization.

/// Whether a `conv1d.weight` tensor is still in the raw torch layout.
///
/// The gated-delta conv is depthwise (`groups == channels`), so a raw torch
/// weight is `[out, 1, kW]` and the converted MLX weight is `[out, kW, 1]`. A
/// tensor of rank < 3 carries no layout information, so it reads as converted:
/// the norm-shift gate in [`sanitize_weights`] keys on this predicate, and a
/// degenerate tensor must not be able to trigger a shift that transposes nothing.
fn is_raw_conv1d_layout(shape: &[i32]) -> bool {
    // The shared rule the OpenXLA gated-delta config reads too (#4191).
    let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
    mlxcel_model_spec::layout::is_raw_conv1d_layout(&dims)
}

/// Options of [`Qwen35Model::load_text_backbone`].
struct TextBackbone<'a> {
    /// Quantization block declared outside `text_config`.
    quantization: Option<&'a serde_json::Value>,
}

/// Restore the `model.` wrapper on a bare text-model layout.
///
/// MOSS-Image's prompt conditioner (and any checkpoint exported from the inner
/// `Qwen3_5TextModel` rather than the `Qwen3_5ForConditionalGeneration` wrapper)
/// stores `embed_tokens.*`, `layers.*` and `norm.*` at the top level. `from_weights`
/// reads the HF spelling (`model.embed_tokens`, `model.layers.N`, `model.norm`),
/// so the bare layout has to be wrapped first. `lm_head.*` is top-level in BOTH
/// layouts and is deliberately left alone, as is anything already wrapped.
///
/// Used by: the Qwen3.5 text backbone loader and the MiniCPM-V 4.6 / MiniCPM-OCR
/// loader in `src/loading/vlm_special.rs`.
pub(crate) fn restore_text_model_prefix(weights: WeightMap) -> WeightMap {
    const WRAPPED: [&str; 3] = ["embed_tokens.", "layers.", "norm."];
    let bare = weights
        .keys()
        .any(|key| WRAPPED.iter().any(|prefix| key.starts_with(prefix)));
    let already_wrapped = weights.keys().any(|key| key.starts_with("model."));
    if !bare || already_wrapped {
        return weights;
    }
    tracing::info!(
        "[Qwen3.5] checkpoint carries the bare text-model layout; restoring the `model.` prefix"
    );
    weights
        .into_iter()
        .map(|(key, value)| {
            if WRAPPED.iter().any(|prefix| key.starts_with(prefix)) {
                (format!("model.{key}"), value)
            } else {
                (key, value)
            }
        })
        .collect()
}

/// Used by: Qwen3.5-family raw-weight sanitization and MiniCPM-OCR's
/// pre-conversion dtype policy. The latter must preserve exactly the scales
/// that the former shifts.
pub(crate) fn is_shifted_norm(key: &str) -> bool {
    [
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        "model.norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    ]
    .iter()
    .any(|suffix| key.ends_with(suffix))
}

///
/// Returns `Err` when the per-expert MoE planes disagree in shape or dtype
/// ([`crate::models::switch_layers::drain_numbered_expert_planes_tracked`]).
pub fn sanitize_weights(
    mut weights: WeightMap,
    config: &Qwen35Config,
) -> Result<WeightMap, String> {
    super::switch_layers::with_stack_cache(&mut weights, |weights, materialized| {
        prepare_checkpoint(weights, config, materialized)
    })?;
    Ok(weights)
}

fn prepare_checkpoint(
    weights: &mut WeightMap,
    config: &Qwen35Config,
    materialized: &mut bool,
) -> Result<(), String> {
    // 1. Detect sanitization needs.
    //
    // The conv1d weight layout is the only reliable raw-vs-converted signal: a raw
    // torch conv1d weight is `[out, in, kW]`, a converted one is `[out, kW, 1]`.
    // The norm shift is gated on that layout alone. An `mtp.` key is not a
    // raw-layout signal: a converted checkpoint that bundles the MTP head (norms
    // already shifted by +1.0, conv1d already transposed) would have its norms
    // shifted a second time, corrupting every RMSNorm. No coverage is lost, because
    // a raw checkpoint carrying `mtp.` weights carries unconverted conv1d weights
    // from the same dump, and every qwen3_5 checkpoint has gated-delta layers.
    //
    // This diverges from mlx-lm, which still gates on `has_mtp or
    // has_unsanitized_conv1d`
    // (https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py).
    // Do not reintroduce the `mtp.` term when syncing against that file.
    //
    // The gate and the transpose below share `is_raw_conv1d_layout`, so the
    // invariant is "the norms shift only if at least one conv1d is actually
    // transposed". A degenerate conv1d tensor of rank < 3 is undecidable, so it
    // reads as converted and fails safe: no transpose, no shift.
    let has_unsanitized_conv1d = weights.iter().any(|(k, v)| {
        k.contains("conv1d.weight") && is_raw_conv1d_layout(&mlxcel_core::array_shape(v))
    });
    let should_shift_norms = has_unsanitized_conv1d;

    // 2. Filter MTP weights
    weights.retain(|k, _| !k.contains("mtp."));

    // 3. Remove lm_head if tied
    if config.tie_word_embeddings {
        weights.remove("lm_head.weight");
    }

    // 4. Conv1d weight transpose and 5. Norm weight shift

    let keys: Vec<String> = weights.keys().cloned().collect();
    for k in &keys {
        // Conv1d weight: moveaxis(2, 1) when the layout is still raw
        if k.contains("conv1d.weight") {
            let v = weights.get(k.as_str()).unwrap();
            if is_raw_conv1d_layout(&mlxcel_core::array_shape(v)) {
                let transposed = mlxcel_core::swap_axes(v, -1, -2);
                weights.insert(k.clone(), transposed);
            }
        }

        // Norm weight shift (+1.0) when should_shift_norms
        if should_shift_norms && is_shifted_norm(k) {
            let v = weights.get(k.as_str()).unwrap();
            let ndim = mlxcel_core::array_shape(v).len();
            if ndim == 1 {
                let one = mlxcel_core::full_f32(&[1], 1.0, mlxcel_core::array_dtype(v));
                let shifted = mlxcel_core::add(v, &one);
                weights.insert(k.clone(), shifted);
            }
        }
    }

    // 6. MoE expert stacking (same as qwen3_next)
    for l in 0..config.num_hidden_layers {
        if !config.is_moe_layer(l) {
            continue;
        }

        let base = format!("model.layers.{}.mlp.switch_mlp", l);
        // Stack into the names `SparseMoeBlock`/`SwitchGLU` actually load
        // (gate_proj/up_proj/down_proj since #588); w1->gate, w3->up, w2->down
        // (issue #670: stacking into the legacy w1/w2/w3 slots left every
        // qwen3.5-MoE checkpoint failing with "Missing weight: ...gate_proj").
        let experts = format!("model.layers.{l}.mlp.experts");
        for (src_proj, dst_proj) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
            crate::models::switch_layers::drain_expert_bank(
                weights,
                &experts,
                src_proj,
                &format!("{base}.{dst_proj}"),
                materialized,
                Some(config.num_experts),
            )?;
        }

        // Handle per-expert gate_proj/up_proj/down_proj naming variant.
        // Checkpoints that store experts under `experts.{e}.gate_proj.weight`
        // instead of `experts.{e}.w1.weight` use this layout; the names map
        // straight onto the block's own gate/up/down slots (issue #670).
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            // Skip if this target slot is already populated by the w1/w2/w3 pass above.
            if weights.contains_key(format!("{}.{}.weight", base, proj).as_str()) {
                continue;
            }
            crate::models::switch_layers::drain_expert_bank(
                weights,
                &experts,
                proj,
                &format!("{base}.{proj}"),
                materialized,
                Some(config.num_experts),
            )?;
        }
    }

    // 7. MoE gate_up_proj split (for qwen3_5_moe format)
    for l in 0..config.num_hidden_layers {
        let gate_up_key = format!("model.layers.{}.mlp.experts.gate_up_proj", l);
        if let Some(gate_up) = weights.remove(&gate_up_key) {
            let shape = mlxcel_core::array_shape(&gate_up);
            // shape: [num_experts, gate_up_size, hidden] or similar
            // mid = shape[-2] // 2
            let mid = shape[shape.len() - 2] / 2;
            let ndims = shape.len();

            // gate_proj = gate_up[..., :mid, :]
            let mut starts = vec![0i32; ndims];
            let mut stops: Vec<i32> = shape.clone();
            stops[ndims - 2] = mid;
            let gate_proj = mlxcel_core::slice(&gate_up, &starts, &stops);

            // up_proj = gate_up[..., mid:, :]
            starts[ndims - 2] = mid;
            stops[ndims - 2] = shape[ndims - 2];
            let up_proj = mlxcel_core::slice(&gate_up, &starts, &stops);

            let base = format!("model.layers.{}.mlp.switch_mlp", l);
            weights.insert(format!("{}.gate_proj.weight", base), gate_proj);
            weights.insert(format!("{}.up_proj.weight", base), up_proj);

            // Move down_proj if present
            let down_key = format!("model.layers.{}.mlp.experts.down_proj", l);
            if let Some(down) = weights.remove(&down_key) {
                weights.insert(format!("{}.down_proj.weight", base), down);
            }
        }
    }

    // 8. Rename legacy stacked switch_mlp.{w1,w3,w2} → switch_mlp.{gate_proj,
    // up_proj,down_proj}. SparseMoeBlock loads the gate/up/down names since
    // #588; pre-stacked checkpoints that already ship them pass through
    // untouched, and w1/w2/w3-style exports are renamed forward (issue #670:
    // the old direction renamed gate_proj INTO w1 and broke every
    // qwen3.5-MoE checkpoint).
    let rename_map = [
        ("switch_mlp.w1.", "switch_mlp.gate_proj."),
        ("switch_mlp.w3.", "switch_mlp.up_proj."),
        ("switch_mlp.w2.", "switch_mlp.down_proj."),
    ];
    let keys_to_rename: Vec<String> = weights
        .keys()
        .filter(|k| rename_map.iter().any(|(from, _)| k.contains(from)))
        .cloned()
        .collect();
    for key in keys_to_rename {
        for (from, to) in &rename_map {
            if key.contains(from) {
                let new_key = key.replace(from, to);
                if let Some(v) = weights.remove(&key) {
                    weights.insert(new_key, v);
                }
                break;
            }
        }
    }

    Ok(())
}

/// Sanitize weights for MoE wrapper variant (qwen3_5_moe)
/// Handles language_model prefix stripping and gate_up_proj splitting
pub fn sanitize_moe_weights(
    weights: WeightMap,
    config: &Qwen35Config,
) -> Result<WeightMap, String> {
    sanitize_weights(unwrap_moe_weights(weights), config)
}

/// Keep the cache scope open until construction drops any partial model.
pub(crate) fn with_moe_weights<T>(
    weights: WeightMap,
    config: &Qwen35Config,
    build: impl FnOnce(&mut WeightMap) -> Result<T, String>,
) -> Result<T, String> {
    super::switch_layers::with_owned_stack_cache(
        |m| with_text_weights_tracked(unwrap_moe_weights(weights), config, m, build),
        std::convert::identity,
    )
}

/// VLM loaders have already split and canonicalized the text namespace.
pub(crate) fn with_text_weights_tracked<T>(
    mut weights: WeightMap,
    config: &Qwen35Config,
    materialized: &mut bool,
    build: impl FnOnce(&mut WeightMap) -> Result<T, String>,
) -> Result<T, String> {
    prepare_checkpoint(&mut weights, config, materialized)?;
    build(&mut weights)
}

fn unwrap_moe_weights(weights: WeightMap) -> WeightMap {
    let mut sanitized = WeightMap::new();

    for (key, value) in weights {
        // Skip vision tower weights
        if key.starts_with("vision_tower") || key.starts_with("model.visual") {
            continue;
        }

        // Strip the VLM wrapper root (`model.language_model.` or
        // `language_model.`) with the rule the OpenXLA loader resolves too
        // (#4191).
        let new_key = mlxcel_model_spec::tensor_names::TensorFamily::Qwen35Text.to_canonical(&key);

        sanitized.insert(new_key, value);
    }

    // Handle gate_up_proj split for MoE
    let keys: Vec<String> = sanitized.keys().cloned().collect();
    for key in &keys {
        if key.contains("experts.gate_up_proj") && sanitized.contains_key(key.as_str()) {
            let gate_up = sanitized.remove(key).unwrap();
            let shape = mlxcel_core::array_shape(&gate_up);
            let ndims = shape.len();
            let mid = shape[ndims - 2] / 2;

            let mut starts = vec![0i32; ndims];
            let mut stops: Vec<i32> = shape.clone();
            stops[ndims - 2] = mid;
            let gate_proj = mlxcel_core::slice(&gate_up, &starts, &stops);

            starts[ndims - 2] = mid;
            stops[ndims - 2] = shape[ndims - 2];
            let up_proj = mlxcel_core::slice(&gate_up, &starts, &stops);

            let base = key.replace("experts.gate_up_proj", "switch_mlp");
            sanitized.insert(format!("{}.gate_proj.weight", base), gate_proj);
            sanitized.insert(format!("{}.up_proj.weight", base), up_proj);

            // Move down_proj
            let down_key = key.replace("experts.gate_up_proj", "experts.down_proj");
            if let Some(down) = sanitized.remove(&down_key) {
                sanitized.insert(format!("{}.down_proj.weight", base), down);
            }
        }
    }

    sanitized
}

// LanguageModel trait implementation.
impl LanguageModel for Qwen35Model {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches(input, None, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches(input_ids, input_embeddings, None)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    /// Hand out a shared-buffer handle to the input embedding table for
    /// the DFlash drafter's lazy-bind path. The upstream
    /// `z-lab/Qwen3.5-4B-DFlash` checkpoint omits `embed_tokens.weight`
    /// and resolves it from this Qwen 3.5 target during
    /// `mlxcel_core::drafter::Drafter::bind`.
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    /// Hand out the untied output projection for DFlash draft checkpoints
    /// that bind their `lm_head` from the target at runtime (for example the
    /// 27B drafter).
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        self.lm_head.as_ref().map(UnifiedLinear::clone_shared)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.execution_plan.len()
    }

    /// Full attention on the attention layers, GatedDeltaNet recurrent state
    /// on the linear ones (issue #3254), one entry per visit. The default
    /// `sequence_state_layout()` reads this and answers scheduler-owned.
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.visit_layers()
                .map(|layer| self.layer_kind(layer.is_linear))
                .collect(),
        )
    }

    /// State for one scheduler sequence: an attention layer takes its injected
    /// mode and a linear layer declares the GatedDeltaNet slots.
    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.make_layer_states())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(QWEN35_LAYER_STATE_SNAPSHOT)
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn supports_batched_prefill(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        false
    }

    fn supports_paged_decode_backend(&self) -> bool {
        true
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Gated-delta linear layers hold no KV (issue #2790). Derived from the
    /// same table the pool allocates from.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes
            .storage_modes(|layer_idx| match self.visit_layer(layer_idx) {
                Some(layer) => self.layer_kind(layer.is_linear),
                None => LayerStateKind::None,
            })
    }

    fn reset_runtime_state(&self) {
        // Used by: bare single-row runs outside an engine sequence. Reset
        // the fallback cache slot for fresh CLI / benchmark runs. Do not
        // clear the MRoPE fallback here: VLM callers populate it during
        // embedding preparation immediately before generation.
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        // The cache state is the pool's. Drop the per-sequence MRoPE entry so
        // the map cannot grow as sequences cycle through.
        self.release_mrope_sequence(seq_id);
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "Qwen 3.5 forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_forward_row(row_idx, row, shape[1])?;
        }
        let selected = request.row_selection(rows.len())?;
        if let [state] = rows {
            return Ok(self.forward_with_mrope_state(
                request.input_ids,
                request.input_embeddings,
                state,
                request.seq_id(0),
                selected.for_row(0),
            ));
        }
        if request.input_embeddings.is_some() {
            return Err("Qwen 3.5 forward: a multi-row batch takes token ids only".to_string());
        }
        let Some(ids) = request.seq_ids else {
            return Err("Qwen 3.5 forward: a multi-row batch needs sequence ids".to_string());
        };
        if ids.len() != rows.len() {
            return Err("Qwen 3.5 requires one sequence id per batch row".to_string());
        }

        // A masked batch, and a batched prefill under a quantized KV mode
        // (row-split sidecars are not supported), run row by row.
        let row_by_row = request.mask.is_some()
            || (shape[1] != 1 && !self.configured_attention_kv_modes_all_fp16());
        if row_by_row {
            let mut result: Option<UniquePtr<MlxArray>> = None;
            for (row_idx, state) in rows.iter_mut().enumerate() {
                let input = mlxcel_core::slice(
                    request.input_ids,
                    &[row_idx as i32, 0],
                    &[row_idx as i32 + 1, shape[1]],
                );
                let logits = self.forward_with_mrope_state(
                    &input,
                    None,
                    state,
                    Some(ids[row_idx]),
                    selected.for_row(row_idx),
                );
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "Qwen 3.5 forward: empty batch".to_string());
        }
        if shape[1] != 1 {
            return Ok(self.forward_batched_prefill(request.input_ids, rows, selected));
        }

        // Batched decode: one `[B, 1]` step over every row's layer state.
        Ok(self.forward_batched_decode_with_layer_states(request.input_ids, ids, rows))
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches(input_ids, None, seq_id)
    }

    // The prefill entry points: project only the sampled row through the LM
    // head instead of slicing it out of the full-sequence logits (#3045).
    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches_at(input_ids, None, None, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches_at(input_ids, None, seq_id, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches_at(input_ids, input_embeddings, seq_id, Some(last_pos))
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_sequence_caches(input_ids, input_embeddings, seq_id)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape.len(), 2, "Qwen 3.5 batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "Qwen 3.5 input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "Qwen 3.5 requires one sequence id per batch row"
            );
            let mut unique = std::collections::HashSet::with_capacity(ids.len());
            for &id in ids {
                assert!(
                    unique.insert(id),
                    "Qwen 3.5 batched decode: duplicate model-owned sequence state for sequence {id}"
                );
            }
        }

        // Scheduler rows carry their state through `forward_layer_state`.
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        match batch_caches.len() {
            0 => mlxcel_core::zeros(&[0, 1, 1], dtype::FLOAT32),
            1 => self.forward_with_sequence_id(input_ids, None, batch_caches[0], None),
            // Preserve the legacy no-id fallback-slot semantics.
            _ => self.forward_batched_rows_sequential(input_ids, batch_caches),
        }
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        eos_token_ids_from_config(&self.config)
    }
}

/// The `qwen3_5` family tag and the hybrid tensor names its layers are
/// stored under, as the scheduler's generic snapshot code reads them (issue
/// #3254).
pub(crate) const QWEN35_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "qwen3_5",
    label: "Qwen 3.5",
    encoding: LayerStateEncoding::Hybrid,
};

/// EOS ids declared by a Qwen3.5 config, falling back to the stock pair.
pub(crate) fn eos_token_ids_from_config(config: &Qwen35Config) -> Vec<i32> {
    match &config.eos_token_id {
        Some(serde_json::Value::Number(value)) => value
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .map_or_else(|| vec![248046, 248044], |id| vec![id]),
        Some(serde_json::Value::Array(values)) => {
            let declared: Vec<i32> = values
                .iter()
                .filter_map(serde_json::Value::as_i64)
                .filter_map(|id| i32::try_from(id).ok())
                .collect();
            if declared.is_empty() {
                vec![248046, 248044]
            } else {
                declared
            }
        }
        _ => vec![248046, 248044], // stock Qwen 3.5 EOS tokens
    }
}

#[cfg(test)]
mod sanitize_tests {
    use super::{Qwen35Config, sanitize_moe_weights, sanitize_weights};
    use mlxcel_core::weights::WeightMap;

    /// The wrapper roots are stripped with the shared spec rule (#4191) to the
    /// same keys the hand-written rewrite produced: `model.language_model.` to
    /// `model.`, `language_model.` dropped, bare keys kept, vision skipped.
    #[test]
    fn sanitize_moe_weights_strips_each_vlm_root() {
        let config = moe_config(1, 0);
        let mut weights = WeightMap::new();
        for key in [
            "model.language_model.layers.0.input_layernorm.weight",
            "language_model.model.norm.weight",
            "language_model.lm_head.weight",
            "model.embed_tokens.weight",
            "model.visual.blocks.0.norm1.weight",
            "vision_tower.blocks.0.norm1.weight",
        ] {
            weights.insert(
                key.to_string(),
                mlxcel_core::from_slice_f32(&[1.0, 2.0], &[2]),
            );
        }
        let result = sanitize_moe_weights(weights, &config).unwrap();
        let mut keys: Vec<&str> = result.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "lm_head.weight",
                "model.embed_tokens.weight",
                "model.layers.0.input_layernorm.weight",
                "model.norm.weight",
            ]
        );
    }

    fn moe_config(num_layers: usize, num_experts: usize) -> Qwen35Config {
        serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_5",
            "hidden_size": 16,
            "num_hidden_layers": num_layers,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 0,
            "full_attention_interval": 4,
            "vocab_size": 100
        }))
        .expect("minimal qwen3.5-moe test config")
    }

    #[test]
    fn sanitize_weights_stacks_per_expert_gate_up_down_proj_names() {
        // Per-expert layout with gate_proj/up_proj/down_proj naming (not w1/w2/w3).
        // The names map straight onto the block's gate/up/down slots (#670).
        let num_experts: usize = 3;
        let out = 4i32;
        let in_dim = 8i32;
        let config = moe_config(1, num_experts);

        let mut weights = WeightMap::new();
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                weights.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj),
                    mlxcel_core::from_slice_f32(
                        &vec![e as f32; (out * in_dim) as usize],
                        &[out, in_dim],
                    ),
                );
            }
        }

        let result = sanitize_weights(weights, &config).unwrap();

        // Each projection must be stacked into the slots the block loads.
        for dst in ["gate_proj", "up_proj", "down_proj"] {
            let key = format!("model.layers.0.mlp.switch_mlp.{}.weight", dst);
            let arr = result
                .get(key.as_str())
                .unwrap_or_else(|| panic!("missing stacked weight at {key}"));
            let shape = mlxcel_core::array_shape(arr);
            assert_eq!(
                shape,
                vec![num_experts as i32, out, in_dim],
                "stacked shape for {dst} should be [num_experts, out, in_dim]"
            );
        }

        // Per-expert source keys must be consumed.
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let key = format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj);
                assert!(
                    !result.contains_key(key.as_str()),
                    "source key {key} should be removed after stacking"
                );
            }
        }
    }

    #[test]
    fn sanitize_weights_refuses_mismatched_expert_shapes() {
        // Expert 1's w1 has another shape: the load must fail with the key
        // instead of `stack` aborting the process (issue #3297).
        let config = moe_config(1, 3);
        for (src_proj, dst_proj) in [("w1", "gate_proj"), ("up_proj", "up_proj")] {
            let mut weights = WeightMap::new();
            for e in 0..3 {
                let cols = if e == 1 { 6 } else { 8 };
                weights.insert(
                    format!("model.layers.0.mlp.experts.{e}.{src_proj}.weight"),
                    mlxcel_core::from_slice_f32(&vec![0.0; 4 * cols], &[4, cols as i32]),
                );
            }
            let Err(err) = sanitize_weights(weights, &config) else {
                panic!("a mismatched expert must fail the sanitize");
            };
            assert!(
                err.contains(&format!("model.layers.0.mlp.experts.1.{src_proj}.weight")),
                "{dst_proj}: {err}"
            );
            assert!(err.contains("[4, 6]") && err.contains("[4, 8]"), "{err}");
        }
    }

    #[test]
    fn sanitize_weights_preserves_per_expert_gate_up_down_stack_order() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let num_experts: usize = 2;
        let out = 2i32;
        let in_dim = 4i32;
        let config = moe_config(1, num_experts);

        let mut weights = WeightMap::new();
        for expert in 0..num_experts {
            for (proj, base) in [
                ("gate_proj", 10.0_f32),
                ("up_proj", 20.0_f32),
                ("down_proj", 30.0_f32),
            ] {
                let value = base + expert as f32;
                weights.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", expert, proj),
                    mlxcel_core::from_slice_f32(
                        &vec![value; (out * in_dim) as usize],
                        &[out, in_dim],
                    ),
                );
            }
        }

        let result = sanitize_weights(weights, &config).unwrap();

        for (proj, base) in [
            ("gate_proj", 10.0_f32),
            ("up_proj", 20.0_f32),
            ("down_proj", 30.0_f32),
        ] {
            let key = format!("model.layers.0.mlp.switch_mlp.{}.weight", proj);
            let arr = result
                .get(key.as_str())
                .unwrap_or_else(|| panic!("missing stacked weight at {key}"));
            assert_eq!(
                mlxcel_core::array_shape(arr),
                vec![num_experts as i32, out, in_dim],
                "stacked shape for {proj} should be [num_experts, out, in_dim]"
            );

            for expert in 0..num_experts {
                let actual = mlxcel_core::slice(
                    arr,
                    &[expert as i32, 0, 0],
                    &[expert as i32 + 1, out, in_dim],
                );
                let expected = mlxcel_core::from_slice_f32(
                    &vec![base + expert as f32; (out * in_dim) as usize],
                    &[1, out, in_dim],
                );
                let close = mlxcel_core::allclose(&actual, &expected, 1e-6, 1e-6);
                mlxcel_core::eval(&close);
                assert!(
                    mlxcel_core::item_bool(&close),
                    "{proj} expert {expert} should preserve its source values"
                );
            }
        }
    }

    #[test]
    fn sanitize_weights_stacks_per_expert_gate_up_down_proj_with_scales_biases() {
        // Quantized per-expert gate_proj layout: weight + scales + biases per expert.
        let num_experts: usize = 2;
        let out = 4i32;
        let packed_in = 1i32; // 4-bit packed: in_dim=8 -> 8/8=1 uint32 per row
        let num_groups = 1i32;
        let config = moe_config(1, num_experts);

        let mut weights = WeightMap::new();
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let prefix = format!("model.layers.0.mlp.experts.{}.{}", e, proj);
                weights.insert(
                    format!("{}.weight", prefix),
                    mlxcel_core::from_slice_f32(
                        &vec![0.0; (out * packed_in) as usize],
                        &[out, packed_in],
                    ),
                );
                weights.insert(
                    format!("{}.scales", prefix),
                    mlxcel_core::from_slice_f32(
                        &vec![1.0; (out * num_groups) as usize],
                        &[out, num_groups],
                    ),
                );
                weights.insert(
                    format!("{}.biases", prefix),
                    mlxcel_core::from_slice_f32(
                        &vec![0.0; (out * num_groups) as usize],
                        &[out, num_groups],
                    ),
                );
            }
        }

        let result = sanitize_weights(weights, &config).unwrap();

        for (dst, suffix) in [
            ("gate_proj", "weight"),
            ("gate_proj", "scales"),
            ("gate_proj", "biases"),
            ("down_proj", "weight"),
            ("down_proj", "scales"),
            ("down_proj", "biases"),
            ("up_proj", "weight"),
            ("up_proj", "scales"),
            ("up_proj", "biases"),
        ] {
            let key = format!("model.layers.0.mlp.switch_mlp.{}.{}", dst, suffix);
            assert!(
                result.contains_key(key.as_str()),
                "stacked quantized tensor missing at {key}"
            );
        }
    }

    #[test]
    fn sanitize_weights_gate_up_down_proj_does_not_clobber_w1_w2_w3() {
        // When both naming conventions appear in the same checkpoint, the w1/w2/w3
        // pass runs first and populates the slots; the gate_proj pass must not
        // overwrite them.  Verified by checking that the gate_proj source keys
        // survive (not consumed) while the w1 stacked output is present.
        let num_experts: usize = 2;
        let out = 4i32;
        let in_dim = 8i32;
        let config = moe_config(1, num_experts);

        let mut weights = WeightMap::new();
        // Populate via the w1/w2/w3 naming.
        for e in 0..num_experts {
            for proj in ["w1", "w2", "w3"] {
                weights.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj),
                    mlxcel_core::from_slice_f32(
                        &vec![1.0; (out * in_dim) as usize],
                        &[out, in_dim],
                    ),
                );
            }
        }
        // Add gate_proj-named tensors for the same layer.
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                weights.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj),
                    mlxcel_core::from_slice_f32(
                        &vec![2.0; (out * in_dim) as usize],
                        &[out, in_dim],
                    ),
                );
            }
        }

        let result = sanitize_weights(weights, &config).unwrap();

        // The stacked gate/up/down slots must exist (from the w1/w2/w3 source,
        // which runs first and wins the slot).
        for dst in ["gate_proj", "up_proj", "down_proj"] {
            let key = format!("model.layers.0.mlp.switch_mlp.{}.weight", dst);
            assert!(
                result.contains_key(key.as_str()),
                "stacked {dst} should be present"
            );
        }
        // The gate_proj source keys should be untouched (not consumed) because
        // the slot was already filled by the w1/w2/w3 pass.
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let key = format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj);
                assert!(
                    result.contains_key(key.as_str()),
                    "source key {key} should remain when slot is already filled"
                );
            }
        }
    }

    /// The missing gate behind issue #670: sanitize output must actually LOAD
    /// through the shared `SwitchGLU` (which requests gate/up/down since
    /// #588), for every naming convention checkpoints ship. Output-key-only
    /// assertions passed against the wrong convention while every real
    /// qwen3.5-MoE checkpoint failed with "Missing weight: ...gate_proj".
    #[test]
    fn sanitize_output_loads_through_switch_glu_for_all_naming_conventions() {
        use crate::models::qwen3_next::SwitchGLU;

        let num_experts: usize = 2;
        let out = 4i32;
        let in_dim = 8i32;
        let next_config: crate::models::qwen3_next::Qwen3NextConfig =
            serde_json::from_value(serde_json::json!({
                "model_type": "qwen3_next",
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "intermediate_size": 32,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 0,
                "full_attention_interval": 4,
                "vocab_size": 100
            }))
            .expect("minimal qwen3_next config");

        let mk = |vals: f32| {
            mlxcel_core::from_slice_f32(&vec![vals; (out * in_dim) as usize], &[out, in_dim])
        };

        // Convention A: per-expert w1/w2/w3. B: per-expert gate/up/down.
        // C: pre-stacked gate/up/down. D: pre-stacked (legacy) w1/w2/w3.
        let mut variants: Vec<(&str, WeightMap)> = Vec::new();

        let mut a = WeightMap::new();
        for e in 0..num_experts {
            for proj in ["w1", "w2", "w3"] {
                a.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj),
                    mk(1.0),
                );
            }
        }
        variants.push(("per-expert w1/w2/w3", a));

        let mut b = WeightMap::new();
        for e in 0..num_experts {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                b.insert(
                    format!("model.layers.0.mlp.experts.{}.{}.weight", e, proj),
                    mk(1.0),
                );
            }
        }
        variants.push(("per-expert gate/up/down", b));

        let mut c = WeightMap::new();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            c.insert(
                format!("model.layers.0.mlp.switch_mlp.{}.weight", proj),
                mlxcel_core::from_slice_f32(
                    &vec![1.0; (num_experts as i32 * out * in_dim) as usize],
                    &[num_experts as i32, out, in_dim],
                ),
            );
        }
        variants.push(("pre-stacked gate/up/down", c));

        let mut d = WeightMap::new();
        for proj in ["w1", "w2", "w3"] {
            d.insert(
                format!("model.layers.0.mlp.switch_mlp.{}.weight", proj),
                mlxcel_core::from_slice_f32(
                    &vec![1.0; (num_experts as i32 * out * in_dim) as usize],
                    &[num_experts as i32, out, in_dim],
                ),
            );
        }
        variants.push(("pre-stacked legacy w1/w2/w3", d));

        let config = moe_config(1, num_experts);
        for (label, weights) in variants {
            let sanitized = sanitize_weights(weights, &config).unwrap();
            SwitchGLU::from_weights(&sanitized, &next_config, "model.layers.0.mlp.switch_mlp")
                .unwrap_or_else(|e| panic!("SwitchGLU must load after sanitize for {label}: {e}"));
        }
    }

    /// An NVFP4 export from NVIDIA ModelOpt or compressed-tensors
    /// (`RedHatAI/Qwen3.6-35B-A3B-NVFP4`) stores each expert as its own
    /// linear, and the repack leaves that expert's tensor scale beside its
    /// plane. The stacking pass took `weight` / `scales` / `biases` only, so
    /// the scales stayed behind and the expert loader refused the plane
    /// (`... was left unstacked`). They are now stacked into the
    /// `[num_experts]` output multiplier, under both per-expert namings.
    #[test]
    fn sanitize_weights_stacks_per_expert_nvfp4_tensor_scales() {
        use crate::models::qwen3_next::SwitchGLU;
        use crate::models::switch_layers::{
            expect_native_nvfp4_load, insert_modelopt_expert_plane, stacked_inv_global_scale,
        };

        let num_experts: usize = 2;
        let config: Qwen35Config = serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_5",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 0,
            "full_attention_interval": 4,
            "vocab_size": 100
        }))
        .expect("minimal qwen3.5-moe test config");
        let prefix = "model.layers.0.mlp.switch_mlp";
        // (source names, in the gate / up / down order of the block's slots)
        for names in [["gate_proj", "up_proj", "down_proj"], ["w1", "w3", "w2"]] {
            let mut weights = WeightMap::new();
            for e in 0..num_experts {
                for (j, (src, (out, input))) in names
                    .into_iter()
                    .zip([(32, 64), (32, 64), (64, 32)])
                    .enumerate()
                {
                    insert_modelopt_expert_plane(
                        &mut weights,
                        &format!("model.layers.0.mlp.experts.{e}.{src}"),
                        out,
                        input,
                        (1 + e + j) as f32 * 0.5,
                        (e * 3 + j) as u32,
                    );
                }
            }

            let weights = sanitize_weights(weights, &config).unwrap();

            for (j, proj) in ["gate_proj", "up_proj", "down_proj"]
                .into_iter()
                .enumerate()
            {
                let want: Vec<f32> = (0..num_experts).map(|e| (1 + e + j) as f32 * 0.5).collect();
                assert_eq!(
                    stacked_inv_global_scale(&weights, &format!("{prefix}.{proj}")),
                    want,
                    "{names:?}"
                );
            }
            assert!(
                !weights.keys().any(|k| k.contains(".experts.")),
                "{names:?}: no per-expert key is left behind"
            );
            expect_native_nvfp4_load(
                SwitchGLU::from_weights(&weights, &config.to_qwen3next_config(), prefix),
                prefix,
                "the stacked planes load through the Qwen3.5 expert block",
            );
        }
    }
}

/// Regression coverage for the `mtp_capable_target` hardening (issue #1165
/// review): `metal_is_available()` is necessary but not sufficient for MTP
/// byte-identity, the checkpoint's GDN geometry must also satisfy the
/// chain-parity kernel's shape contract. This module pins the config-level
/// predicate directly, without needing a Metal device or a full model.
#[cfg(test)]
mod chain_parity_gate_tests {
    use super::{Qwen35Config, qwen35_config_supports_chain_parity_kernel};

    /// `linear_key_head_dim` matches the published `mlx-community` Qwen 3.5 /
    /// 3.8 checkpoints (Dk=128); the shape the parity kernel was built for.
    fn published_shape_config() -> Qwen35Config {
        serde_json::from_value(serde_json::json!({
            "model_type": "qwen3_5",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "linear_num_value_heads": 48,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "full_attention_interval": 4,
            "vocab_size": 100
        }))
        .expect("minimal qwen3.5 test config")
    }

    #[test]
    fn accepts_the_published_checkpoint_geometry() {
        assert!(qwen35_config_supports_chain_parity_kernel(
            &published_shape_config()
        ));
    }

    #[test]
    fn declines_a_key_head_dim_not_a_multiple_of_32() {
        // Mirrors the `linear_key_head_dim: 4` shape already exercised by
        // `sanitize_output_loads_through_switch_glu_for_all_naming_conventions`.
        // Not hypothetical: a shape this small tree already tests with.
        let mut config = published_shape_config();
        config.linear_key_head_dim = 4;
        assert!(!qwen35_config_supports_chain_parity_kernel(&config));
    }

    #[test]
    fn declines_a_non_integral_value_to_key_head_ratio() {
        let mut config = published_shape_config();
        config.linear_num_value_heads = 15; // 15 % 16 != 0
        assert!(!qwen35_config_supports_chain_parity_kernel(&config));
    }
}

#[cfg(test)]
#[path = "qwen3_5_dflash_probe_tests.rs"]
mod qwen3_5_dflash_probe_tests;

#[cfg(test)]
#[path = "qwen3_5_rope_attribution_tests.rs"]
mod qwen3_5_rope_attribution_tests;

#[cfg(test)]
#[path = "qwen3_5_prefill_memory_tests.rs"]
mod qwen3_5_prefill_memory_tests;

#[path = "qwen3_5_visits.rs"]
mod qwen3_5_visits;
pub(crate) use qwen3_5_visits::LoopInstall;

#[path = "qwen3_5_visit_speculation.rs"]
mod qwen3_5_visit_speculation;
use qwen3_5_visit_speculation::{VisitTaps, one_row_length};

#[path = "qwen3_5_sensenova_loop.rs"]
mod qwen3_5_sensenova_loop;
