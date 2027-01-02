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

//! Architecture-aware KV-cache memory estimation (epic #52, TIER 1).
//!
//! The flat formula `num_layers × 2 × num_kv_heads × head_dim × ctx × elem ×
//! batch` is only correct for plain full-context MHA/GQA (Llama, Qwen3). It
//! mis-estimates — sometimes by 100×+ — for the architectures mlxcel actually
//! runs:
//!
//! - **Sliding-window** (Gemma 2/3/3n/4, RecurrentGemma's attention layers):
//!   sliding layers cap their KV at the window, not the full context, so the
//!   flat formula *overcounts* at long context. Gemma 3 splits layers — one in
//!   every `sliding_window_pattern` is global (full context), the rest are
//!   windowed.
//! - **MLA / compressed KV** (DeepSeek): V3/V3.2 cache a low-rank latent
//!   (`kv_lora_rank + qk_rope_head_dim`) shared across heads — far smaller than
//!   the per-head formula (*overcount*). V3.2 and GLM-5 also cache the
//!   `index_head_dim`-wide DSA indexer key in the latent's slot. So do the other families that always
//!   cache the latent pair (`mla::caches_mla_latent_pair`). V2 follows the
//!   runtime: it caches the latent where absorbed decode is selected
//!   (`mla::absorbed_enabled`, the default on Metal since #3131 and on CUDA
//!   and ROCm since #3133) and the KV cache is FP16, and the *decompressed* K/V
//!   (`num_heads × (qk_nope + qk_rope + v_head_dim)`) otherwise, which can be
//!   *larger* than `2 × num_kv_heads × head_dim` (*undercount*, dangerous for a
//!   budget).
//! - **Hybrid attention+SSM** (Jamba, NemotronH, RecurrentGemma, Qwen3-Next):
//!   only the attention layers hold a context-proportional KV cache; the
//!   recurrent/Mamba layers carry an O(1) state, negligible for budgeting. The
//!   flat formula counts every layer as attention (*overcount*). Raon-1 is the
//!   exception: its RDA layers' f32 delta-rule state is about 48.8 MB per
//!   sequence, so `total_bytes` adds it once per sequence (issue #3457).
//! - **Pure SSM / attention-free** (Mamba, Mamba2, Z1T): no KV cache at all
//!   (*phantom* KV). Z1T keeps an O(1) AFT-conv pool and conv window per layer.
//!
//! This module parses `config.json` into a set of homogeneous [`KvGroup`]s and
//! sums their context-aware footprint. It degrades gracefully: any model whose
//! special fields are absent falls back to the standard full-context formula,
//! reproducing the previous behaviour exactly. The per-architecture field names
//! and cache shapes are taken from mlxcel's own model implementations (see the
//! comments on each branch of [`classify`]).

use std::path::Path;

use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::hardware::KV_CACHE_ALLOC_STEP;
use serde_json::Value;

use crate::execution::config_fields::{
    HEAD_DIM_KEYS, HIDDEN_SIZE_KEYS, LAYER_COUNT_KEYS, NUM_HEADS_KEYS, get_u64,
    resolve_num_kv_heads,
};

/// Which KV architecture [`estimate_kv_arch`] detected, for labelling output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvArchKind {
    /// Plain full-context MHA/GQA (Llama, Qwen3).
    Standard,
    /// Some or all attention layers bound their KV to a sliding window.
    SlidingWindow,
    /// KV cached as a compressed low-rank latent: DeepSeek V3/V3.2, the
    /// latent-pair families, and DeepSeek V2 where it absorbs
    /// ([`deepseek_v2_caches_latent`]).
    MlaCompressed,
    /// DeepSeek V2 where it does not absorb: KV cached decompressed (per-head).
    MlaDecompressed,
    /// Attention + recurrent/SSM layers; only attention layers hold KV.
    Hybrid,
    /// Pure SSM (Mamba/Mamba2) or attention-free (Z1T): no
    /// context-proportional KV cache.
    PureSsm,
}

impl KvArchKind {
    /// Short label for `mlxcel inspect`.
    pub fn label(self) -> &'static str {
        match self {
            KvArchKind::Standard => "standard attention",
            KvArchKind::SlidingWindow => "sliding-window attention",
            KvArchKind::MlaCompressed => "MLA (compressed latent)",
            KvArchKind::MlaDecompressed => "MLA (decompressed)",
            KvArchKind::Hybrid => "hybrid attention + recurrent",
            KvArchKind::PureSsm => "pure SSM (no KV cache)",
        }
    }
}

/// One homogeneous group of KV-holding layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KvGroup {
    /// Number of layers in the group.
    layers: u64,
    /// K+V elements stored per token per layer (K and V already summed).
    elems_per_token: u64,
    /// Sliding-window cap in tokens; `None` for full-context layers.
    window: Option<u64>,
    /// Bytes per token per layer when the group's storage is not
    /// `elems_per_token` elements of one width: an affine-quantized MLA
    /// latent (packed latent, group scales and biases, FP16 rope stream).
    /// `None` for every element-width group.
    fixed_bytes_per_token: Option<u64>,
}

impl KvGroup {
    /// Bytes one token costs in one layer of this group.
    fn bytes_per_token(&self, int8: bool) -> u64 {
        self.fixed_bytes_per_token
            .unwrap_or_else(|| self.elems_per_token.saturating_mul(elem_bytes(int8)))
    }
}

/// How the KV cache is sized: the cache mode plus whether one layer stays FP16.
///
/// `--kv-bits 8` with `--kv-skip-last-layer` (the default) builds the last
/// layer at FP16 and the rest INT8 (`BatchKvQuantConfig::resolve_layer_modes`),
/// which a bare [`KVCacheMode`] cannot express. Every estimator takes
/// `impl Into<KvSizing>`, so a caller that has only a mode passes it unchanged
/// (#3153).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSizing {
    /// The mode the layers are built in.
    pub mode: KVCacheMode,
    /// True when the last layer stays FP16 while the others use `mode`.
    pub fp16_last_layer: bool,
    /// True when `--swa-full` lifts sliding-window caps so sliding layers
    /// size at the full context length (issue #3257).
    pub swa_full: bool,
}

impl KvSizing {
    /// Every layer in `mode`.
    #[must_use]
    pub const fn uniform(mode: KVCacheMode) -> Self {
        Self {
            mode,
            fp16_last_layer: false,
            swa_full: false,
        }
    }

    /// Return a copy with `--swa-full` full-context sliding sizing set.
    #[must_use]
    pub const fn with_swa_full(mut self, swa_full: bool) -> Self {
        self.swa_full = swa_full;
        self
    }
}

impl From<KVCacheMode> for KvSizing {
    fn from(mode: KVCacheMode) -> Self {
        Self::uniform(mode)
    }
}

/// Architecture-aware KV estimate produced by [`estimate_kv_arch`].
#[derive(Debug, Clone)]
pub struct KvArchEstimate {
    /// Total KV-cache bytes at the requested context/batch/dtype.
    pub total_bytes: u64,
    /// Bytes contributed by sliding-window layers (`window.is_some()`), sized
    /// either at their window or at the full context when windows are lifted
    /// (`estimate_kv_arch_unwindowed_from_config` or `KvSizing::swa_full`).
    pub sliding_bytes: u64,
    /// Steady-state marginal bytes per *additional* token: the sum over
    /// full-context (uncapped) layers only. Sliding/SSM layers stop growing
    /// past their window, so they contribute 0 to the long-context margin.
    /// This is the meaningful "cost per token" once the window is saturated.
    pub marginal_bytes_per_token: u64,
    /// Detected architecture class.
    pub kind: KvArchKind,
    /// One-line human description for `mlxcel inspect`.
    pub detail: String,
}

/// Windowed vs full-size sliding-layer KV estimates for `--swa-full` startup
/// logging (issue #3257).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingKvEstimate {
    /// Sliding-layer KV bytes with the checkpoint's sliding window applied.
    pub windowed_bytes: u64,
    /// Sliding-layer KV bytes with `--swa-full` keeping every sliding block up
    /// to `ctx_len`.
    pub full_bytes: u64,
    /// Total KV bytes (sliding + global) with windows applied.
    pub total_windowed_bytes: u64,
    /// Total KV bytes (sliding + global) with windows lifted (`--swa-full`).
    pub total_full_bytes: u64,
}

/// Round a token count up to the next [`KV_CACHE_ALLOC_STEP`] (256) so the
/// estimate matches the cache's actual block pre-allocation.
fn round_ctx(tokens: u64) -> u64 {
    tokens
        .saturating_add(KV_CACHE_ALLOC_STEP - 1)
        .checked_div(KV_CACHE_ALLOC_STEP)
        .unwrap_or(0)
        .saturating_mul(KV_CACHE_ALLOC_STEP)
}

fn elem_bytes(int8: bool) -> u64 {
    if int8 { 1 } else { 2 }
}

fn get_str<'a>(obj: &'a Value, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(|v| v.as_str())
}

/// Per-head attention dimensions for full-attention layers.
struct AttnDims {
    num_kv_heads: u64,
    head_dim: u64,
}

/// Parse the per-head dimensions. Returns `None` when `head_dim` is underivable
/// (no explicit field and no `hidden_size / num_heads`), which signals the
/// caller that a standard / sliding / hybrid KV figure cannot be computed. The
/// MLA and pure-SSM paths do not call this — they size their cache from
/// architecture-specific fields and need only the layer count.
///
/// Field names come from [`crate::execution::config_fields`], shared with the
/// activation estimator and the KV-cache-mode advisor so the three never
/// disagree about which spellings a config may use. The KV-head count goes
/// through `resolve_num_kv_heads`, which honours GPT-BigCode's boolean
/// `multi_query` as one shared head.
fn attn_dims(text: &Value) -> Option<AttnDims> {
    let num_heads = get_u64(text, NUM_HEADS_KEYS).unwrap_or(1).max(1);
    let num_kv_heads = resolve_num_kv_heads(text, num_heads);
    let head_dim = match get_u64(text, HEAD_DIM_KEYS) {
        Some(h) => h,
        None => get_u64(text, HIDDEN_SIZE_KEYS)?
            .checked_div(num_heads)
            .unwrap_or(64),
    };
    Some(AttnDims {
        num_kv_heads,
        head_dim,
    })
}

/// Standard per-layer K+V element count: `2 × num_kv_heads × head_dim`.
fn standard_elems(dims: &AttnDims) -> u64 {
    2u64.saturating_mul(dims.num_kv_heads)
        .saturating_mul(dims.head_dim)
}

/// K+V element count for a full-attention layer of a `layer_types` model.
///
/// Uses the dedicated global geometry when the config declares one
/// (`global_head_dim`, with `num_global_key_value_heads` defaulting to the
/// sliding layers' KV-head count) and the shared dims otherwise, so Gemma 3n
/// and any config without the fields keep the previous figure.
///
/// A transformers 5.15+ Gemma 4 config writes that geometry as
/// `per_layer_config` instead (#3215), which is resolved first, through the
/// rule the model loader uses.
fn global_attention_elems(text: &Value, dims: &AttnDims) -> u64 {
    if let Some(elems) = per_layer_config_elems(text, dims) {
        return elems;
    }
    match get_u64(text, &["global_head_dim"]).filter(|d| *d > 0) {
        Some(head_dim) => {
            let heads = get_u64(text, &["num_global_key_value_heads"])
                .filter(|h| *h > 0)
                .unwrap_or(dims.num_kv_heads);
            2u64.saturating_mul(heads).saturating_mul(head_dim)
        }
        None => standard_elems(dims),
    }
}

/// K+V element count for a full-attention layer whose geometry comes from a
/// Gemma 4 `per_layer_config`, or `None` when the config has no such block.
///
/// `None` as well when the block does not resolve (an entry on a sliding
/// layer, differing shapes, another family's schema under the same key): the
/// caller then keeps the figure it computed before this block was read. The
/// memory preflight is not where a config is rejected; the loader reports
/// the block with the upstream message.
fn per_layer_config_elems(text: &Value, dims: &AttnDims) -> Option<u64> {
    let per_layer = text.get("per_layer_config")?.as_object()?;
    let layer_types: Vec<&str> = text
        .get("layer_types")?
        .as_array()?
        .iter()
        .map(|layer_type| layer_type.as_str().unwrap_or_default())
        .collect();
    let (head_dim, kv_heads) =
        mlxcel_core::gemma4_per_layer::gemma4_global_attention_from_per_layer_config(
            Some(per_layer),
            &layer_types,
            usize::try_from(dims.head_dim).ok()?,
            usize::try_from(dims.num_kv_heads).ok()?,
        )
        .ok()??;
    Some(
        2u64.saturating_mul(kv_heads as u64)
            .saturating_mul(head_dim as u64),
    )
}

/// How many times a looped decoder runs its layer stack, 1 for every other
/// family. Nanbeige's `effective_num_loops`: `len(loop_loss_weights) + 1`
/// when the list is non-empty, `num_loops` (default 1) otherwise.
///
/// Used by: [`classify`].
fn nanbeige_loop_count(text: &Value, model_type: &str) -> u64 {
    if model_type != "nanbeige" {
        return 1;
    }
    let weights = text
        .get("loop_loss_weights")
        .and_then(Value::as_array)
        .map_or(0, Vec::len) as u64;
    if weights > 0 {
        weights.saturating_add(1)
    } else {
        get_u64(text, &["num_loops"]).unwrap_or(1).max(1)
    }
}

/// Count the attention (KV-holding) layers of a hybrid model, trying each
/// layer-typing scheme mlxcel's hybrid models use. Returns `None` when no
/// hybrid scheme is present (the model is not hybrid).
fn count_attention_layers(text: &Value, num_layers: u64) -> Option<u64> {
    // Explicit per-layer arrays (Jamba `layers_block_type`, RecurrentGemma
    // `block_types`, Gemma3n/4 use `layer_types` but that is sliding, handled
    // elsewhere). An entry is attention when it names attention / "*".
    for key in ["layers_block_type", "block_types"] {
        if let Some(arr) = text.get(key).and_then(|v| v.as_array()) {
            let n = arr
                .iter()
                .filter(|e| {
                    e.as_str()
                        .map(|s| {
                            let s = s.to_ascii_lowercase();
                            s.contains("attention") || s == "attn" || s == "*"
                        })
                        .unwrap_or(false)
                })
                .count() as u64;
            return Some(n);
        }
    }
    // NemotronH `hybrid_override_pattern`: a string (or char array) where "*"
    // marks an attention layer (vs "M" mamba, "-" / "E" others).
    if let Some(pat) = get_str(text, "hybrid_override_pattern") {
        return Some(pat.chars().filter(|c| *c == '*').count() as u64);
    }
    if let Some(arr) = text
        .get("hybrid_override_pattern")
        .and_then(|v| v.as_array())
    {
        let n = arr
            .iter()
            .filter(|e| e.as_str().map(|s| s == "*").unwrap_or(false))
            .count() as u64;
        return Some(n);
    }
    // Jamba periodic schedule: layer i is attention when
    // `(i + attn_layer_offset) % attn_layer_period == 0`.
    if let Some(period) = get_u64(text, &["attn_layer_period"]).filter(|p| *p > 0) {
        let offset = get_u64(text, &["attn_layer_offset"]).unwrap_or(0);
        // Multiples of `period` in `[offset, offset + num_layers)`, in closed
        // form: the layer count comes from an untrusted config.json and a
        // walk over it would stall startup sizing.
        let n = offset
            .saturating_add(num_layers)
            .div_ceil(period)
            .saturating_sub(offset.div_ceil(period));
        return Some(n);
    }
    // Qwen3-Next: full attention when `(i + 1) % full_attention_interval == 0`,
    // excluding `mlp_only_layers`.
    if let Some(interval) = get_u64(text, &["full_attention_interval"]).filter(|p| *p > 0) {
        let mlp_only: std::collections::HashSet<u64> = text
            .get("mlp_only_layers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|e| e.as_u64()).collect())
            .unwrap_or_default();
        // `num_layers / interval` layers satisfy the interval; drop the
        // listed MLP-only ones among them. Closed form for the same reason as
        // above.
        let excluded = mlp_only
            .iter()
            .filter(|i| **i < num_layers && (**i + 1).is_multiple_of(interval))
            .count() as u64;
        let n = (num_layers / interval).saturating_sub(excluded);
        return Some(n);
    }
    None
}

/// The MLA layer count of a Kimi Linear / Kimi K3 stack, whose
/// `linear_attn_config.kda_layers` lists the 1-indexed KDA layers, or of a
/// Raon-1 stack, whose `rda_config.rda_layers` lists its 1-indexed RDA
/// layers; every other layer is MLA. The recurrent layers hold state, no KV,
/// so only the MLA layers take the latent rate (#3162, #3225). Entries
/// outside `1..=num_layers` and repeats are ignored. Returns `None` when the
/// config has no such list.
fn kda_hybrid_mla_layers(text: &Value, num_layers: u64) -> Option<u64> {
    let kda = text
        .get("linear_attn_config")
        .and_then(|c| c.get("kda_layers"))
        .or_else(|| text.get("rda_config").and_then(|c| c.get("rda_layers")))?
        .as_array()?;
    let kda: std::collections::HashSet<u64> = kda
        .iter()
        .filter_map(Value::as_u64)
        .filter(|layer| (1..=num_layers).contains(layer))
        .collect();
    Some(num_layers.saturating_sub(kda.len() as u64))
}

/// Per-sequence bytes of a Raon-1 stack's RDA recurrent state, or `None`
/// without an `rda_config` (issue #3457). Each RDA layer keeps a float32
/// `[H, D, D]` delta-rule state and a `[K - 1, 3 * H * D]` raw conv window in
/// the bf16 activation dtype (`models::raon_rda::RaonDeltaCache`). Unlike the
/// O(1) state of the other hybrids this is not negligible: 48.8 MB per
/// sequence on Raon-1 mini, against 2.4 MB of latent per 1k tokens. It does
/// not grow with the context, so it enters `total_bytes` only.
///
/// `num_heads` / `head_dim` fall back to the attention fields and the kernel
/// to 4, as `Raon1MiniConfig` resolves them.
fn rda_recurrent_state_bytes(text: &Value, num_layers: u64) -> Option<u64> {
    let rda = text.get("rda_config")?;
    let layers: std::collections::HashSet<u64> = rda
        .get("rda_layers")?
        .as_array()?
        .iter()
        .filter_map(Value::as_u64)
        .filter(|layer| (1..=num_layers).contains(layer))
        .collect();
    let heads = get_u64(rda, &["num_heads"]).or_else(|| get_u64(text, NUM_HEADS_KEYS))?;
    let head_dim = get_u64(rda, &["head_dim"])
        .or_else(|| get_u64(text, HEAD_DIM_KEYS))
        .or_else(|| get_u64(text, HIDDEN_SIZE_KEYS).and_then(|h| h.checked_div(heads)))?;
    let kernel = get_u64(rda, &["conv_kernel_size"]).unwrap_or(4);
    let state = heads
        .saturating_mul(head_dim)
        .saturating_mul(head_dim)
        .saturating_mul(4);
    let conv = kernel
        .saturating_sub(1)
        .saturating_mul(3)
        .saturating_mul(heads)
        .saturating_mul(head_dim)
        .saturating_mul(2);
    Some((layers.len() as u64).saturating_mul(state.saturating_add(conv)))
}

/// The blocks of a NemoChonk (Mistral 5) stack as `(attention, gdp)`, or
/// `None` for another family. Its `layer_types` lists mixers only.
fn nemochonk_mixers(text: &Value) -> Option<(u64, u64)> {
    get_u64(text, &["linear_num_householder"])?;
    let types = text.get("layer_types")?.as_array()?;
    let gdp = types
        .iter()
        .filter(|t| t.as_str() == Some("linear_attention"))
        .count() as u64;
    Some(((types.len() as u64).saturating_sub(gdp), gdp))
}

/// Per-sequence bytes of a NemoChonk stack's GDP state, or `None` for another
/// family: a float32 `[H, Dv, Dk]` state and the last `K - 1` bf16 conv
/// inputs, `H * (Dk + R * (Dk + Dv))` wide, per GDP block. About 28 MB on the
/// released geometry, whatever the context.
fn nemochonk_recurrent_state_bytes(text: &Value) -> Option<u64> {
    let (_, gdp) = nemochonk_mixers(text)?;
    let steps = get_u64(text, &["linear_num_householder"])?;
    let heads = get_u64(text, &["linear_num_key_heads"])?;
    let dk = get_u64(text, &["linear_key_head_dim"])?;
    let dv = get_u64(text, &["linear_value_head_dim"])?;
    let kernel = get_u64(text, &["linear_conv_kernel_dim"])?;
    let state = heads
        .saturating_mul(dk)
        .saturating_mul(dv)
        .saturating_mul(4);
    let channels =
        heads.saturating_mul(dk.saturating_add(steps.saturating_mul(dk.saturating_add(dv))));
    let conv = kernel
        .saturating_sub(1)
        .saturating_mul(channels)
        .saturating_mul(2);
    Some(gdp.saturating_mul(state.saturating_add(conv)))
}

/// HF `Gemma3TextConfig` defaults for the fields a real `text_config` often
/// omits (gemma-3-4b-it-4bit carries only `hidden_size`, `intermediate_size`,
/// `num_hidden_layers`, `sliding_window`). Without these, [`attn_dims`] falls
/// back to `head_dim = hidden_size / num_heads` with `num_heads` defaulting to
/// 1, which overstates the per-token footprint by roughly 2.6× on the 4B
/// (issue #1980). Applied only when the corresponding field is absent from
/// the config; an explicit value always wins.
const GEMMA3_DEFAULT_NUM_ATTENTION_HEADS: u64 = 8;
const GEMMA3_DEFAULT_NUM_KEY_VALUE_HEADS: u64 = 4;
const GEMMA3_DEFAULT_HEAD_DIM: u64 = 256;
const GEMMA3_DEFAULT_SLIDING_WINDOW_PATTERN: u64 = 6;

/// Fill in the Gemma 3 config defaults above for whichever of
/// `num_attention_heads` / `num_key_value_heads` / `head_dim` /
/// `sliding_window_pattern` the config omits. Returns `text` unchanged
/// (cloned) for every other `model_type`.
fn apply_gemma3_defaults(text: &Value, mt: &str) -> Value {
    if mt != "gemma3" && mt != "gemma3_text" {
        return text.clone();
    }
    let has_num_heads = get_u64(text, NUM_HEADS_KEYS).is_some();
    let has_num_kv_heads = get_u64(text, &["num_key_value_heads"]).is_some();
    let has_head_dim = get_u64(text, HEAD_DIM_KEYS).is_some();
    let has_sliding_window_pattern = get_u64(text, &["sliding_window_pattern"]).is_some();

    let mut merged = text.clone();
    let Some(obj) = merged.as_object_mut() else {
        return merged;
    };
    if !has_num_heads {
        obj.insert(
            "num_attention_heads".to_string(),
            GEMMA3_DEFAULT_NUM_ATTENTION_HEADS.into(),
        );
    }
    if !has_num_kv_heads {
        obj.insert(
            "num_key_value_heads".to_string(),
            GEMMA3_DEFAULT_NUM_KEY_VALUE_HEADS.into(),
        );
    }
    if !has_head_dim {
        obj.insert("head_dim".to_string(), GEMMA3_DEFAULT_HEAD_DIM.into());
    }
    if !has_sliding_window_pattern {
        obj.insert(
            "sliding_window_pattern".to_string(),
            GEMMA3_DEFAULT_SLIDING_WINDOW_PATTERN.into(),
        );
    }
    merged
}

/// Nemotron-H's per-layer block names (`layers_block_type`, or the
/// transformers 5 alias `layer_types`) mapped to `hybrid_override_pattern`
/// codes through the model's own table, the way `NemotronHConfig::post_init`
/// derives the pattern. Going through the table keeps `linear_attention` (an
/// `M` layer) out of the attention count, which a name match on "attention"
/// would not.
///
/// `None` when the model is not Nemotron-H, when the config carries the
/// pattern itself (the model reads that first), when there is no block-name
/// array, or when a name is one the model would refuse to load.
fn nemotron_h_block_codes(text: &Value, mt: &str) -> Option<Vec<&'static str>> {
    let present = |key: &str| text.get(key).filter(|v| !v.is_null());
    if mt != "nemotron_h" || present("hybrid_override_pattern").is_some() {
        return None;
    }
    present("layers_block_type")
        .or_else(|| present("layer_types"))?
        .as_array()?
        .iter()
        .map(|entry| {
            let name = entry.as_str()?;
            crate::models::nemotron_h::NEMOTRON_H_BLOCK_NAMES
                .iter()
                .find(|(known, _)| *known == name)
                .map(|(_, code)| *code)
        })
        .collect()
}

/// Whether DeepSeek V2 caches the `(kv_latent, k_pe)` latent rather than the
/// decompressed per-head K/V, given whether absorbed decode is selected and
/// the KV cache mode the run builds.
///
/// Mirrors the runtime: the loader folds `kv_b_proj` exactly when
/// `mla::absorbed_enabled()` holds, and each cache is then wrapped as a latent
/// cache only if `MlaLatentCache::supports` accepts it. That check declines
/// every mode `mla::latent_layout_supports_mode` refuses (every Turbo mode;
/// FP16 is held as is and `int8` stores the latent affine-quantized, issue
/// #3155), and the model then keeps decompressed per-head K/V. Calling the shared rule rather than comparing to FP16 keeps the
/// estimate in step when a mode is added. The other decline, a paged-backed
/// cache, cannot reach `deepseek_v2`: the family does not opt into the paged
/// decode backend.
#[must_use]
pub fn deepseek_v2_latent_layout(absorbed: bool, mode: KVCacheMode) -> bool {
    absorbed && mlxcel_core::mla::latent_layout_supports_mode(mode).is_ok()
}

/// [`deepseek_v2_latent_layout`] for this process: absorbed decode as the
/// loader resolves it (`MLXCEL_MLA_ABSORBED` and the fused kernel's
/// availability, read once).
#[must_use]
pub fn deepseek_v2_caches_latent(mode: KVCacheMode) -> bool {
    deepseek_v2_latent_layout(mlxcel_core::mla::absorbed_enabled(), mode)
}

/// How many Hy4 layers own a DSA indexer (`indexer_types[i] == "full"`), and
/// so cache the indexer key beside the latent. Without the list the upstream
/// default applies: layers 0 and 1, then every fourth from layer 5.
fn hy_v4_full_indexer_layers(text: &Value, num_layers: u64) -> u64 {
    match text.get("indexer_types").and_then(Value::as_array) {
        Some(types) => types
            .iter()
            .filter(|kind| kind.as_str() == Some("full"))
            .count() as u64,
        None => (0..num_layers).filter(|i| *i < 2 || i % 4 == 1).count() as u64,
    }
    .min(num_layers)
}

/// Elements per token of LongCat-Flash-Lite-Sparse's indexer-key cache: the
/// key plus the one-column placeholder value, or `None` for any other family
/// and for its dense `attention_method: MLA` form.
fn longcat_sparse_index_elems(text: &Value, model_type: &str) -> Option<u64> {
    if model_type != "longcat_flash_sparse" {
        return None;
    }
    let lsa = text
        .get("attention_method")
        .and_then(Value::as_str)
        .is_none_or(|method| method.eq_ignore_ascii_case("lsa"));
    lsa.then(|| {
        get_u64(text, &["index_head_dim"])
            .unwrap_or(128)
            .saturating_add(1)
    })
}

/// Classify a model's config into KV layer groups and an architecture kind.
///
/// `v2_latent` says whether DeepSeek V2 caches the latent in this run
/// ([`deepseek_v2_caches_latent`]) and `v2_latent_bits` the affine bit width
/// the mode stores a latent at, if any (`mla::latent_cache_bits`).
/// `v2_latent` is read by V2 only; the bit width is also read by the families
/// that store their latent through the quantizing view
/// (`mla::stores_quantized_latent_pair`), whose int8 cache is the affine latent.
fn classify(
    text: &Value,
    wrapper: &Value,
    model_type: &str,
    v2_latent: bool,
    v2_latent_bits: Option<u64>,
) -> Option<(Vec<KvGroup>, KvArchKind)> {
    let mt = model_type.to_ascii_lowercase();
    // A transformers-saved Nemotron-H config describes its stack only through
    // the block-name array, with no layer count: the model takes the count
    // from the array length, and so does the estimate.
    let nemotron_h_codes = nemotron_h_block_codes(text, &mt);
    let num_layers = match &nemotron_h_codes {
        Some(codes) => codes.len() as u64,
        None => get_u64(text, LAYER_COUNT_KEYS)?,
    };
    // Nanbeige runs its layer stack once per loop, each loop with its own KV
    // caches, so it holds `loops x num_hidden_layers` of them (issue #2373).
    let num_layers = num_layers.saturating_mul(nanbeige_loop_count(text, &mt));
    let owned_text = apply_gemma3_defaults(text, &mt);
    let text = &owned_text;

    // 1. Pure SSM — no context-proportional KV cache (needs only the layer count).
    // Z1T (#2364) is attention-free: each layer keeps a fixed-size AFT-conv
    // pool and `ksize - 1` window, so its config carries no attention heads.
    if mt == "mamba" || mt == "mamba2" || mt == "falcon_mamba" || mt == "z1t" {
        return Some((Vec::new(), KvArchKind::PureSsm));
    }

    // GLM-5 Next keeps its sparse latent and pooled indexer keys in
    // recurrent slots, not an MLA `KVCache`, so its `kv_lora_rank` must not
    // reach the MLA branch below (issue #3880).
    if glm5_next_arch::is_glm5_next(&mt)
        && let Some(groups) = glm5_next_arch::groups(text, wrapper)
    {
        return Some((groups, KvArchKind::Hybrid));
    }

    // 2. MLA / compressed KV (DeepSeek). `kv_lora_rank` is the tell. MLA sizes
    //    its cache from explicit latent/rope/v dims, so it needs the head count
    //    but NOT `head_dim` (a config may omit it). V3/V3.2 and the latent-pair
    //    families cache the compressed latent + rope (shared across heads); V2
    //    does too when it absorbs, and caches decompressed per-head otherwise.
    if let Some(kv_lora_rank) = get_u64(text, &["kv_lora_rank"]) {
        let num_heads = get_u64(text, NUM_HEADS_KEYS).unwrap_or(1).max(1);
        let rope = get_u64(text, &["qk_rope_head_dim"]).unwrap_or(64);
        // DeepSeek V2 under `int8` stores the latent as an affine group-64
        // triple and `k_pe` as FP16 (issue #3155). A rank that is not a whole
        // number of groups is declined by `MlaLatentCache::supports`, and the
        // run then keeps decompressed per-head K/V, so it is sized that way.
        let group = mlxcel_core::cache::latent_quant::LATENT_QUANT_GROUP_SIZE as u64;
        let rank_quantizable = kv_lora_rank > 0 && kv_lora_rank.is_multiple_of(group);
        let v2_caches_latent =
            mt == "deepseek_v2" && v2_latent && (v2_latent_bits.is_none() || rank_quantizable);
        // The `DeepSeekV3Attention` families store the same affine latent in
        // every absorption state (issue #3160). A rank the codec cannot group
        // falls back to per-token rows at the element width, sized below.
        //
        // The DSA families cache the indexer key in the same slot as the
        // latent, `[kv_latent | indexer key]` (`src/models/deepseek_v32.rs`),
        // so the slot is `kv_lora_rank + index_head_dim` wide in every mode
        // (issue #3163). A checkpoint with no indexer weights stores the
        // latent alone, which `config.json` does not say, so this is the
        // upper bound for it; `MLXCEL_DSA_DENSE` drops the indexer and its key.
        let index_key = if mlxcel_core::mla::caches_dsa_indexer_key(&mt)
            && !crate::models::deepseek_v32::dsa_dense_fallback_forced()
        {
            get_u64(text, &["index_head_dim"])
                .unwrap_or(crate::models::deepseek_v32::default_index_head_dim() as u64)
        } else {
            0
        };
        // One latent-pair group: `layers` caches whose "K" slot carries an
        // `index_key`-wide indexer key beside the latent.
        let latent_group = |layers: u64, index_key: u64| {
            let key_width = kv_lora_rank.saturating_add(index_key);
            let pair_quantized = mlxcel_core::mla::stores_quantized_latent_pair(&mt)
                && rank_quantizable
                && key_width.is_multiple_of(group);
            // Cached form: (kv_latent[kv_lora_rank] (+ the DSA indexer key),
            // k_pe[qk_rope_head_dim]), which the quantized latent does not
            // store at one element width.
            let elems = key_width.saturating_add(rope);
            // The indexer key of a DSA slot stays 8-bit when the latent is
            // stored narrower (`--mla-latent-quant int4`, issue #3179), which
            // `quantized_key_slot_bytes_per_token` accounts for; with no
            // sidecar or at 8 bits it is the whole-slot rate it always was.
            let fixed_bytes_per_token = v2_latent_bits
                .filter(|_| v2_caches_latent || pair_quantized)
                .map(|bits| {
                    mlxcel_core::mla::quantized_key_slot_bytes_per_token(
                        kv_lora_rank as usize,
                        index_key as usize,
                        rope as usize,
                        bits as usize,
                        group as usize,
                    ) as u64
                });
            KvGroup {
                layers,
                elems_per_token: elems,
                window: None,
                fixed_bytes_per_token,
            }
        };
        if mt.contains("v3")
            || mt.contains("v32")
            || mlxcel_core::mla::caches_mla_latent_pair(&mt)
            || v2_caches_latent
        {
            // Hy4 caches the indexer key on its `full` indexer layers only;
            // a `shared` layer reuses the previous selection and caches the
            // latent alone (`src/models/hy_v4_attention.rs`, #2354).
            // GLM-5.2 does the same under its IndexShare schedule; a GLM-5
            // config resolves to every layer `full` (#2964).
            let full = match mt.as_str() {
                "hy_v4" => Some(hy_v4_full_indexer_layers(text, num_layers)),
                "glm_moe_dsa" => {
                    crate::models::glm_moe_dsa::indexshare::full_indexer_layers(text, num_layers)
                }
                _ => None,
            };
            if let Some(full) = full {
                let groups = [
                    latent_group(full, index_key),
                    latent_group(num_layers.saturating_sub(full), 0),
                ];
                return Some((
                    groups.into_iter().filter(|g| g.layers > 0).collect(),
                    KvArchKind::MlaCompressed,
                ));
            }
            // A KDA hybrid (Kimi Linear, Kimi K3) caches the latent in its
            // MLA layers only. A LongCat decoder layer holds two MLA
            // attentions, each with its own latent cache
            // (`models::longcat_flash_ngram`, #3161).
            let caches_per_layer = if mt.starts_with("longcat_flash") {
                2
            } else {
                1
            };
            let layers = kda_hybrid_mla_layers(text, num_layers)
                .unwrap_or(num_layers)
                .saturating_mul(caches_per_layer);
            let mut groups = vec![latent_group(layers, index_key)];
            // LongCat-Flash-Lite-Sparse's LSA indexer keeps its keys in a
            // third, always-fp16 cache per layer, `[index_head_dim]` plus one
            // placeholder value column (`models::longcat_flash_sparse`,
            // #2362).
            if let Some(index_elems) = longcat_sparse_index_elems(text, &mt) {
                groups.push(KvGroup {
                    layers: num_layers,
                    elems_per_token: index_elems,
                    window: None,
                    fixed_bytes_per_token: Some(index_elems.saturating_mul(2)),
                });
            }
            return Some((groups, KvArchKind::MlaCompressed));
        }
        // V2: decompressed K (num_heads × (qk_nope + qk_rope)) + V
        // (num_heads × v_head_dim). Defaults match the DeepSeek-V2 config.
        let qk_nope = get_u64(text, &["qk_nope_head_dim"]).unwrap_or(128);
        let v_head_dim = get_u64(text, &["v_head_dim"]).unwrap_or(128);
        let per_head = qk_nope.saturating_add(rope).saturating_add(v_head_dim);
        let elems = num_heads.saturating_mul(per_head);
        return Some((
            vec![KvGroup {
                layers: num_layers,
                elems_per_token: elems,
                window: None,
                fixed_bytes_per_token: None,
            }],
            KvArchKind::MlaDecompressed,
        ));
    }

    // Full-attention dimensions (and a derivable `head_dim`) are required for
    // every remaining class. Bail to "unavailable" if they cannot be parsed.
    let dims = attn_dims(text)?;

    // NemoChonk: attention blocks only, each keeping the indexer key beside
    // K and V (`models::mistral5::attention`), always fp16.
    if let Some((layers, _)) = nemochonk_mixers(text) {
        let key = get_u64(text, HEAD_DIM_KEYS)?;
        let elems = key
            .saturating_add(get_u64(text, &["v_head_dim"]).unwrap_or(key))
            .saturating_add(get_u64(text, &["index_head_dim"]).unwrap_or(0));
        return Some((
            vec![KvGroup {
                layers,
                elems_per_token: elems,
                window: None,
                fixed_bytes_per_token: Some(elems.saturating_mul(2)),
            }],
            KvArchKind::Hybrid,
        ));
    }

    // LFM3 interleaves two attention cache lifetimes with a fixed conv tail.
    if mt == "lfm3" {
        let schedule = text.get("layer_types")?.as_array()?;
        let window = get_u64(text, &["sliding_window"]).unwrap_or(256);
        let groups = [
            ("full_attention", None),
            ("sliding_attention", Some(window)),
        ]
        .into_iter()
        .filter_map(|(kind, window)| {
            let layers = schedule.iter().filter(|t| t.as_str() == Some(kind)).count() as u64;
            (layers > 0).then(|| KvGroup {
                layers,
                window,
                elems_per_token: standard_elems(&dims),
                fixed_bytes_per_token: None,
            })
        })
        .collect();
        return Some((groups, KvArchKind::Hybrid));
    }

    // 3. Hybrid attention + recurrent/SSM — only attention layers hold KV.
    let n_attn = match &nemotron_h_codes {
        Some(codes) => Some(codes.iter().filter(|code| **code == "*").count() as u64),
        None => count_attention_layers(text, num_layers),
    };
    if let Some(n_attn) = n_attn {
        // RecurrentGemma bounds its attention layers to `attention_window_size`.
        let window = get_u64(text, &["attention_window_size"]);
        return Some((
            vec![KvGroup {
                layers: n_attn,
                elems_per_token: standard_elems(&dims),
                window,
                fixed_bytes_per_token: None,
            }],
            KvArchKind::Hybrid,
        ));
    }

    // 4. Sliding-window attention (Gemma family). The flat formula overcounts
    //    because windowed layers cap their KV at `sliding_window`.
    if let Some(window) = get_u64(text, &["sliding_window"]).filter(|w| *w > 0)
        && !(mt == "flint" && text["use_sliding_window"] == false)
    {
        let elems = standard_elems(&dims);
        // 4a. Per-layer `layer_types` array (Gemma 3n / 4): each entry is
        //     "full_attention" (global) or "sliding_attention" (windowed).
        if let Some(arr) = text.get("layer_types").and_then(|v| v.as_array()) {
            // Gemma 4 gives its full-attention layers their own KV geometry
            // (`num_global_key_value_heads` x `global_head_dim`, 4 x 512 on
            // the 31B against 16 x 256 for the sliding layers). Sizing them
            // with the sliding dims doubles their footprint.
            let global_elems = global_attention_elems(text, &dims);
            let mut global = 0u64;
            let mut sliding = 0u64;
            for e in arr {
                match e.as_str() {
                    Some(s) if s.eq_ignore_ascii_case("full_attention") => global += 1,
                    Some(_) => sliding += 1,
                    None => {}
                }
            }
            let mut groups = Vec::new();
            if global > 0 {
                groups.push(KvGroup {
                    layers: global,
                    elems_per_token: global_elems,
                    window: None,
                    fixed_bytes_per_token: None,
                });
            }
            if sliding > 0 {
                groups.push(KvGroup {
                    layers: sliding,
                    elems_per_token: elems,
                    window: Some(window),
                    fixed_bytes_per_token: None,
                });
            }
            if !groups.is_empty() {
                return Some((groups, KvArchKind::SlidingWindow));
            }
        }
        // 4b. `sliding_window_pattern` (Gemma 3): layer i is global when
        //     `(i + 1) % pattern == 0`, the rest are windowed. A pattern of 1
        //     means every layer is global (i.e. no real sliding).
        let pattern = get_u64(text, &["sliding_window_pattern"])
            .unwrap_or(1)
            .max(1);
        let global = num_layers / pattern;
        let sliding = num_layers.saturating_sub(global);
        let mut groups = Vec::new();
        if global > 0 {
            groups.push(KvGroup {
                layers: global,
                elems_per_token: elems,
                window: None,
                fixed_bytes_per_token: None,
            });
        }
        if sliding > 0 {
            groups.push(KvGroup {
                layers: sliding,
                elems_per_token: elems,
                window: Some(window),
                fixed_bytes_per_token: None,
            });
        }
        let kind = if sliding > 0 {
            KvArchKind::SlidingWindow
        } else {
            KvArchKind::Standard
        };
        return Some((groups, kind));
    }

    // 5. Standard full-context attention — the original formula.
    Some((
        vec![KvGroup {
            layers: num_layers,
            elems_per_token: standard_elems(&dims),
            window: None,
            fixed_bytes_per_token: None,
        }],
        KvArchKind::Standard,
    ))
}

/// Compute the total bytes, steady-state marginal rate, and sliding-layer
/// bytes for a set of groups.
fn sum_groups(
    groups: &[KvGroup],
    ctx: u64,
    int8: bool,
    batch: u64,
    apply_windows: bool,
) -> (u64, u64, u64) {
    let rounded_ctx = round_ctx(ctx);
    let mut total = 0u64;
    let mut marginal = 0u64;
    let mut sliding = 0u64;
    for g in groups {
        let effective_window = if apply_windows { g.window } else { None };
        let effective = match effective_window {
            Some(w) => rounded_ctx.min(round_ctx(w)),
            None => rounded_ctx,
        };
        let per_layer_at_ctx = g
            .bytes_per_token(int8)
            .saturating_mul(effective)
            .saturating_mul(batch);
        let group_bytes = per_layer_at_ctx.saturating_mul(g.layers);
        total = total.saturating_add(group_bytes);
        if g.window.is_some() {
            sliding = sliding.saturating_add(group_bytes);
        }
        if effective_window.is_none() {
            let per_layer_per_token = g.bytes_per_token(int8).saturating_mul(batch);
            marginal = marginal.saturating_add(per_layer_per_token.saturating_mul(g.layers));
        }
    }
    (total, marginal, sliding)
}

/// Extra bytes one FP16 layer costs over an INT8 one, taking the widest layer
/// of the stack: `(at ctx_len, per additional token)`.
fn fp16_last_layer_extra(
    groups: &[KvGroup],
    ctx: u64,
    batch: u64,
    apply_windows: bool,
) -> (u64, u64) {
    let rounded_ctx = round_ctx(ctx);
    let mut total = 0u64;
    let mut marginal = 0u64;
    for g in groups.iter().filter(|g| g.layers > 0) {
        let effective_window = if apply_windows { g.window } else { None };
        let effective = match effective_window {
            Some(w) => rounded_ctx.min(round_ctx(w)),
            None => rounded_ctx,
        };
        // An FP16 layer against the quantized one: one byte per element for
        // per-head INT8, the FP16 latent against the affine triple for a
        // quantized MLA latent.
        let per_token = g
            .elems_per_token
            .saturating_mul(elem_bytes(false))
            .saturating_sub(g.bytes_per_token(true))
            .saturating_mul(batch);
        total = total.max(per_token.saturating_mul(effective));
        if effective_window.is_none() {
            marginal = marginal.max(per_token);
        }
    }
    (total, marginal)
}

/// Build the human-readable architecture detail line.
fn detail_line(groups: &[KvGroup], kind: KvArchKind) -> String {
    match kind {
        KvArchKind::PureSsm => "pure SSM — no KV cache".to_string(),
        KvArchKind::MlaCompressed => {
            let elems = groups.first().map(|g| g.elems_per_token).unwrap_or(0);
            match groups.first().and_then(|g| g.fixed_bytes_per_token) {
                Some(bytes) => format!(
                    "MLA compressed latent, affine-quantized ({bytes} bytes/token/layer, shared across heads)"
                ),
                None => {
                    format!(
                        "MLA compressed latent ({elems} elems/token/layer, shared across heads)"
                    )
                }
            }
        }
        KvArchKind::MlaDecompressed => {
            "MLA decompressed per-head K/V (DeepSeek-V2 style)".to_string()
        }
        KvArchKind::Hybrid => {
            let attn: u64 = groups.iter().map(|g| g.layers).sum();
            let windowed = groups.iter().any(|g| g.window.is_some());
            if windowed {
                format!("hybrid: {attn} attention layer(s), windowed")
            } else {
                format!("hybrid: {attn} attention layer(s) hold KV (rest recurrent/SSM)")
            }
        }
        KvArchKind::SlidingWindow => {
            let global: u64 = groups
                .iter()
                .filter(|g| g.window.is_none())
                .map(|g| g.layers)
                .sum();
            let sliding: u64 = groups
                .iter()
                .filter(|g| g.window.is_some())
                .map(|g| g.layers)
                .sum();
            let window = groups.iter().find_map(|g| g.window).unwrap_or(0);
            format!("sliding-window: {sliding} layer(s) capped at {window} tokens, {global} global")
        }
        KvArchKind::Standard => {
            let layers: u64 = groups.iter().map(|g| g.layers).sum();
            format!("standard attention ({layers} layers, full context)")
        }
    }
}

/// Architecture-aware KV-cache estimate for `model_dir` at the given
/// context / KV cache mode / batch. Returns `None` only when `config.json` is missing
/// the basic architecture fields (the caller then reports KV as unavailable).
///
/// Pure: reads `model_dir/config.json`, plus one safetensors header when
/// [`fill_dtype_from_weights`] needs it; no MLX state is touched.
#[must_use]
pub fn estimate_kv_arch(
    model_dir: &Path,
    ctx_len: u64,
    kv_mode: impl Into<KvSizing>,
    batch: u64,
) -> Option<KvArchEstimate> {
    let config = crate::execution::config_fields::read_sizing_config(model_dir)?;
    estimate_kv_arch_from_config(&config, ctx_len, kv_mode.into(), batch)
}

/// Resolve the GLM-5 Next activation dtype from the weights in `model_dir`
/// and write it into `config` (issue #3953).
///
/// The weights' headers win over a declared dtype (the loader never casts to
/// the declared one), and the declared dtype is used only when the headers
/// give no answer. Only GLM-5 Next sizes its state by the checkpoint's dtype,
/// so every other family returns without touching a weight file. A missing or
/// unreadable header leaves `config` unchanged. Call this before handing a
/// parsed config to the `*_from_config` estimators when the directory is
/// known.
pub(crate) fn fill_dtype_from_weights(config: &mut Value, model_dir: &Path) {
    glm5_next_arch::fill_dtype_from_weights(config, model_dir);
}

/// [`estimate_kv_arch`] against an already-parsed config value. Split out for
/// testability without touching the filesystem.
#[must_use]
pub fn estimate_kv_arch_from_config(
    config: &Value,
    ctx_len: u64,
    kv_mode: impl Into<KvSizing>,
    batch: u64,
) -> Option<KvArchEstimate> {
    let kv_mode = kv_mode.into();
    estimate_kv_arch_inner(
        config,
        ctx_len,
        kv_mode,
        batch,
        !kv_mode.swa_full,
        deepseek_v2_caches_latent(kv_mode.mode),
    )
}

/// [`estimate_kv_arch_from_config`] with every sliding-window cap lifted, so
/// windowed layers are sized at the full `ctx_len`.
///
/// This is the footprint of a KV state captured before its rotating layers
/// wrap, which is what a prompt-cache history-boundary snapshot holds: the
/// prefill forward leaves every sliding layer unwrapped over the whole
/// segment, and #1145's truncating restore depends on it. Measured on Gemma 4
/// 31B at 3289 tokens: 2.97 GB, against 1.11 GB for the same conversation's
/// window-capped completion snapshot.
#[must_use]
pub fn estimate_kv_arch_unwindowed_from_config(
    config: &Value,
    ctx_len: u64,
    kv_mode: impl Into<KvSizing>,
    batch: u64,
) -> Option<KvArchEstimate> {
    let kv_mode = kv_mode.into();
    estimate_kv_arch_inner(
        config,
        ctx_len,
        kv_mode,
        batch,
        false,
        deepseek_v2_caches_latent(kv_mode.mode),
    )
}

/// Pair the windowed and full-context sliding-layer KV estimates for startup
/// `--swa-full` logging (issue #3257).
///
/// Returns `None` when the config cannot be classified or has no sliding-window
/// layers.
#[must_use]
pub fn estimate_sliding_kv_from_config(
    config: &Value,
    ctx_len: u64,
    kv_mode: impl Into<KvSizing>,
    batch: u64,
) -> Option<SlidingKvEstimate> {
    let base_sizing = kv_mode.into().with_swa_full(false);
    let windowed = estimate_kv_arch_from_config(config, ctx_len, base_sizing, batch)?;
    let full = estimate_kv_arch_unwindowed_from_config(config, ctx_len, base_sizing, batch)?;
    if windowed.sliding_bytes == 0 && full.sliding_bytes == 0 {
        return None;
    }
    Some(SlidingKvEstimate {
        windowed_bytes: windowed.sliding_bytes,
        full_bytes: full.sliding_bytes,
        total_windowed_bytes: windowed.total_bytes,
        total_full_bytes: full.total_bytes,
    })
}

/// Filesystem wrapper around [`estimate_sliding_kv_from_config`].
#[must_use]
pub fn estimate_sliding_kv_from_model_dir(
    model_dir: &Path,
    ctx_len: u64,
    kv_mode: impl Into<KvSizing>,
    batch: u64,
) -> Option<SlidingKvEstimate> {
    let config = crate::execution::config_fields::read_sizing_config(model_dir)?;
    estimate_sliding_kv_from_config(&config, ctx_len, kv_mode, batch)
}

/// Format the `--swa-full` startup `info` line reporting both the windowed and
/// full-size sliding KV estimates at `ctx_len` (issue #3257).
#[must_use]
pub fn format_swa_full_startup_log(ctx_len: u64, est: &SlidingKvEstimate) -> String {
    format!(
        "--swa-full enabled (ctx_len = {ctx_len}): sliding KV per sequence = {} full vs {} windowed",
        crate::execution::memory_estimate::format_bytes(est.full_bytes),
        crate::execution::memory_estimate::format_bytes(est.windowed_bytes),
    )
}

/// Bytes of every sliding-window layer's ring right after a prefill piece of
/// `piece_tokens` tokens: what a ring-only prompt-cache state checkpoint of a
/// Gemma-style model holds (issue #3255). A multi-token append keeps the
/// newest `window - 1` prior rows and the whole piece, so a ring captured at
/// a prefill boundary holds `window - 1 + piece_tokens` rows, not `window`;
/// `piece_tokens = 1` gives the decode-shaped ring. `None` when the config
/// has no windowed layer.
#[must_use]
pub fn sliding_window_ring_bytes_from_config(
    config: &Value,
    kv_mode: impl Into<KvSizing>,
    piece_tokens: u64,
) -> Option<u64> {
    let sizing = kv_mode.into();
    let text = crate::execution::config_fields::kv_decoder_config(config);
    let model_type = crate::execution::config_fields::kv_decoder_model_type(config);
    let model_type = model_type.as_deref().unwrap_or("");
    let v2_latent_bits = mlxcel_core::mla::latent_cache_bits(sizing.mode).map(|bits| bits as u64);
    let (groups, _) = classify(
        &text,
        config,
        model_type,
        deepseek_v2_caches_latent(sizing.mode),
        v2_latent_bits,
    )?;
    let int8 = sizing.mode == KVCacheMode::Int8;
    let bytes = groups
        .iter()
        .filter_map(|g| {
            g.window.map(|window| {
                let rows = window.saturating_sub(1).saturating_add(piece_tokens.max(1));
                g.bytes_per_token(int8)
                    .saturating_mul(rows)
                    .saturating_mul(g.layers)
            })
        })
        .fold(0u64, u64::saturating_add);
    (bytes > 0).then_some(bytes)
}

fn estimate_kv_arch_inner(
    config: &Value,
    ctx_len: u64,
    sizing: KvSizing,
    batch: u64,
    apply_windows: bool,
    v2_latent: bool,
) -> Option<KvArchEstimate> {
    // VLMs nest the decoder under `text_config` (DeepSeek-VL2: under
    // `language_config`); `model_type` may live at the top level (the VLM
    // type) or inside the decoder section (the decoder type).
    let text = crate::execution::config_fields::kv_decoder_config(config);
    let model_type = crate::execution::config_fields::kv_decoder_model_type(config);
    let model_type = model_type.as_deref().unwrap_or("");

    // The width the latent is packed at in this mode: 8, or 4 under
    // `--mla-latent-quant int4` (issue #3179).
    let v2_latent_bits = mlxcel_core::mla::latent_cache_bits(sizing.mode).map(|bits| bits as u64);
    let (groups, kind) = classify(&text, config, model_type, v2_latent, v2_latent_bits)?;
    // The detail line describes the architecture, so it keeps the windows even
    // when the byte figure below ignores them.
    let mut detail = detail_line(&groups, kind);
    // Only INT8 narrows the storage; the Turbo modes keep the FP16 width here,
    // which overestimates their packed V side (the safe direction). A
    // quantized MLA latent carries its own rate (`fixed_bytes_per_token`).
    let int8 = sizing.mode == KVCacheMode::Int8;
    let (mut total_bytes, mut marginal_bytes_per_token, sliding_bytes) =
        sum_groups(&groups, ctx_len, int8, batch, apply_windows);
    if int8 && sizing.fp16_last_layer {
        // The last layer stays FP16 (`--kv-skip-last-layer`), one byte wider
        // per element. The stack's order is not kept here, so charge the
        // widest layer: exact for a uniform stack, and for a sliding/hybrid
        // one it rounds up (the last layer may be a narrower or non-KV one).
        let (total_extra, marginal_extra) =
            fp16_last_layer_extra(&groups, ctx_len, batch, apply_windows);
        total_bytes = total_bytes.saturating_add(total_extra);
        marginal_bytes_per_token = marginal_bytes_per_token.saturating_add(marginal_extra);
    }
    // Raon-1's RDA layers hold a fixed per-sequence state (issue #3457).
    let num_layers = get_u64(&text, LAYER_COUNT_KEYS).unwrap_or(0);
    if let Some(state) = rda_recurrent_state_bytes(&text, num_layers).filter(|s| *s > 0) {
        total_bytes = total_bytes.saturating_add(state.saturating_mul(batch));
        detail.push_str(&format!(
            "; plus {:.1} MB RDA recurrent state per sequence",
            state as f64 / 1e6
        ));
    }
    // NemoChonk's GDP blocks do too (issue #4663).
    if let Some(state) = nemochonk_recurrent_state_bytes(&text).filter(|s| *s > 0) {
        total_bytes = total_bytes.saturating_add(state.saturating_mul(batch));
        detail.push_str(&format!(
            "; plus {:.1} MB GDP recurrent state per sequence",
            state as f64 / 1e6
        ));
    }
    // GLM-5 Next's KDA layers hold a fixed per-sequence state (issue #3880).
    if glm5_next_arch::is_glm5_next(&model_type.to_ascii_lowercase())
        && let Some(state) = glm5_next_arch::fixed_state_bytes(&text, config).filter(|s| *s > 0)
    {
        total_bytes = total_bytes.saturating_add(state.saturating_mul(batch));
        detail.push_str(&format!(
            "; plus {:.1} MB KDA recurrent state per sequence",
            state as f64 / 1e6
        ));
    }
    Some(KvArchEstimate {
        total_bytes,
        sliding_bytes,
        marginal_bytes_per_token,
        kind,
        detail,
    })
}

#[path = "kv_arch_glm5_next.rs"]
mod glm5_next_arch;

#[cfg(test)]
#[path = "kv_arch_glm5_next_tests.rs"]
mod glm5_next_tests;

#[cfg(test)]
#[path = "kv_arch_latent_pair_tests.rs"]
mod latent_pair_tests;

#[cfg(test)]
#[path = "kv_arch_dsa_tests.rs"]
mod dsa_tests;

#[cfg(test)]
#[path = "kv_arch_latent_option_tests.rs"]
mod latent_option_tests;

#[cfg(test)]
#[path = "kv_arch_rda_tests.rs"]
mod rda_state_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const FP16: u64 = 2;

    fn est(cfg: &Value, ctx: u64) -> KvArchEstimate {
        estimate_kv_arch_from_config(cfg, ctx, KVCacheMode::Fp16, 1).expect("estimate")
    }

    #[test]
    fn sensenova_hostile_layer_counts_use_the_closed_form_hybrid_count() {
        // The closed forms match the per-layer walk they replaced.
        for (layers, period, offset) in [(0u64, 1u64, 0u64), (32, 4, 0), (33, 8, 4), (7, 3, 5)] {
            let jamba = json!({"attn_layer_period": period, "attn_layer_offset": offset});
            let walked = (0..layers)
                .filter(|i| (i + offset).is_multiple_of(period))
                .count() as u64;
            assert_eq!(count_attention_layers(&jamba, layers), Some(walked));
            let next = json!({"full_attention_interval": period, "mlp_only_layers": [3, 7, 7, 99]});
            let walked = (0..layers)
                .filter(|i| (i + 1).is_multiple_of(period) && ![3, 7, 99].contains(i))
                .count() as u64;
            assert_eq!(count_attention_layers(&next, layers), Some(walked));
        }
        // A hostile count returns at once instead of walking 2^40 layers.
        let next = json!({"full_attention_interval": 4});
        assert_eq!(count_attention_layers(&next, 1 << 40), Some(1 << 38));
    }

    #[test]
    fn standard_matches_flat_formula() {
        let cfg = json!({
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::Standard);
        // 32 layers × 2 × 8 kv heads × 128 × 8192 × 2 bytes.
        assert_eq!(e.total_bytes, 32 * 2 * 8 * 128 * 8192 * FP16);
        assert_eq!(e.marginal_bytes_per_token, 32 * 2 * 8 * 128 * FP16);
    }

    #[test]
    fn nanbeige_counts_one_kv_cache_per_layer_per_loop() {
        // The published 3B config: 22 layers run twice hold 44 caches.
        let cfg = json!({
            "model_type": "nanbeige",
            "num_hidden_layers": 22,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_loops": 2,
            "loop_loss_weights": [],
        });
        let e = est(&cfg, 1024);
        assert_eq!(e.kind, KvArchKind::Standard);
        assert_eq!(e.marginal_bytes_per_token, 44 * 2 * 8 * 128 * FP16);
        let mut weighted = cfg.clone();
        weighted["loop_loss_weights"] = json!([0.3, 0.3]);
        assert_eq!(
            est(&weighted, 1024).marginal_bytes_per_token,
            66 * 2 * 8 * 128 * FP16
        );
        let mut llama = cfg;
        llama["model_type"] = json!("llama");
        assert_eq!(
            est(&llama, 1024).marginal_bytes_per_token,
            22 * 2 * 8 * 128 * FP16
        );
    }

    #[test]
    fn gqa_head_dim_from_hidden_when_absent() {
        let cfg = json!({
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "hidden_size": 2048, // head_dim = 128
        });
        let e = est(&cfg, 256);
        // num_kv_heads defaults to num_heads (16), head_dim 128.
        assert_eq!(e.total_bytes, 4 * 2 * 16 * 128 * 256 * FP16);
    }

    #[test]
    fn sliding_window_pattern_splits_global_and_windowed() {
        // Gemma3: 1 in every 6 layers is global, the rest windowed at 1024.
        let cfg = json!({
            "num_hidden_layers": 12,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::SlidingWindow);
        let elems = 2 * 256; // 2 (K+V) × 1 kv_head × 256 head_dim
        let global = 12 / 6; // 2 global layers, full ctx (8192)
        let sliding = 12 - global; // 10 windowed layers, capped at 1024
        let expected = global * elems * 8192 * FP16 + sliding * elems * 1024 * FP16;
        assert_eq!(e.total_bytes, expected);
        // Only the 2 global layers grow per token at steady state.
        assert_eq!(e.marginal_bytes_per_token, global * elems * FP16);
    }

    #[test]
    fn gemma3_missing_head_fields_use_hf_defaults() {
        // gemma-3-4b-it-4bit's real text_config shape (#1980): no
        // num_attention_heads / num_key_value_heads / head_dim /
        // sliding_window_pattern at all. Without the Gemma 3 defaults,
        // attn_dims falls back to num_heads=1, head_dim=hidden_size/1=2560,
        // which overstates the per-token footprint ~2.6x (348 KB vs the real
        // ~139 KB measured on the checkpoint).
        let cfg = json!({
            "model_type": "gemma3_text",
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 34,
            "sliding_window": 1024,
        });
        let e = estimate_kv_arch_unwindowed_from_config(&cfg, 8192, KVCacheMode::Fp16, 1)
            .expect("estimate");
        // HF Gemma3TextConfig defaults: num_attention_heads=8,
        // num_key_value_heads=4, head_dim=256. Snapshot sizing strips the
        // sliding window (#1978), so every one of the 34 layers contributes
        // its per-token rate: 34 x 2 x 4 x 256 x 2 bytes/token.
        assert_eq!(e.marginal_bytes_per_token, 34 * 2 * 4 * 256 * FP16);
    }

    #[test]
    fn gemma3_explicit_head_fields_win_over_defaults() {
        // An explicit config value must never be overridden by the Gemma 3
        // default, even when other head fields are absent.
        let cfg = json!({
            "model_type": "gemma3_text",
            "hidden_size": 2560,
            "num_hidden_layers": 34,
            "num_attention_heads": 16,
            "sliding_window": 1024,
        });
        let e = estimate_kv_arch_unwindowed_from_config(&cfg, 8192, KVCacheMode::Fp16, 1)
            .expect("estimate");
        // num_attention_heads=16 is explicit and is kept; num_key_value_heads
        // is still absent so it takes the Gemma 3 default (4), independently
        // of num_attention_heads, and head_dim falls back to the Gemma 3
        // default (256) since it is also absent.
        assert_eq!(e.marginal_bytes_per_token, 34 * 2 * 4 * 256 * FP16);
    }

    #[test]
    fn sliding_window_is_a_massive_saving_vs_flat() {
        let cfg = json!({
            "num_hidden_layers": 26,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
        });
        let arch = est(&cfg, 32768).total_bytes;
        let flat = 26u64 * 2 * 256 * 32768 * FP16; // naive full-ctx (1 kv_head)
        assert!(
            arch < flat / 4,
            "sliding-window estimate {arch} should be far below flat {flat}"
        );
    }

    #[test]
    fn layer_types_array_counts_global_vs_sliding() {
        let cfg = json!({
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "sliding_window": 512,
            "layer_types": [
                "sliding_attention", "sliding_attention",
                "sliding_attention", "full_attention"
            ],
        });
        let e = est(&cfg, 4096);
        assert_eq!(e.kind, KvArchKind::SlidingWindow);
        let elems = 2 * 64; // 1 kv_head × 64 head_dim
        let expected = elems * 4096 * FP16 + 3 * elems * 512 * FP16;
        assert_eq!(e.total_bytes, expected);
    }

    #[test]
    fn flint_can_disable_its_declared_window() {
        let mut cfg = json!({"model_type":"flint","num_hidden_layers":2,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":64,"sliding_window":4,
            "layer_types":["sliding_attention","full_attention"]});
        let mixed = est(&cfg, 4096);
        cfg["use_sliding_window"] = json!(false);
        let all_full = est(&cfg, 4096);
        assert_eq!(all_full.kind, KvArchKind::Standard);
        assert_eq!(
            all_full.marginal_bytes_per_token,
            2 * mixed.marginal_bytes_per_token
        );
    }

    /// Gemma 4 31B's text config: 50 sliding layers at 16 x 256 and 10
    /// full-attention layers at their own 4 x 512.
    fn gemma4_31b_text() -> Value {
        let mut layer_types = Vec::new();
        for i in 0..60 {
            layer_types.push(if (i + 1) % 6 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            });
        }
        json!({
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 60,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "layer_types": layer_types,
            },
        })
    }

    #[test]
    fn layer_types_global_layers_use_their_own_geometry() {
        let e = est(&gemma4_31b_text(), 8192);
        let sliding = 50 * 2 * 16 * 256 * 1024 * FP16;
        let global = 10 * 2 * 4 * 512 * 8192 * FP16;
        assert_eq!(e.total_bytes, sliding + global);
        assert_eq!(e.marginal_bytes_per_token, 10 * 2 * 4 * 512 * FP16);
    }

    /// The 31B geometry as transformers 5.15+ writes it (#3215): no
    /// `global_head_dim` / `num_global_key_value_heads`, one
    /// `per_layer_config` entry per full-attention layer.
    fn gemma4_31b_per_layer_text() -> Value {
        let mut cfg = gemma4_31b_text();
        let text = cfg["text_config"].as_object_mut().expect("text_config");
        text.remove("global_head_dim");
        text.remove("num_global_key_value_heads");
        let per_layer: serde_json::Map<String, Value> = (0..60)
            .filter(|i| (i + 1) % 6 == 0)
            .map(|i| {
                (
                    format!("{i:02}"),
                    json!({"head_dim": 512, "num_key_value_heads": 4}),
                )
            })
            .collect();
        text.insert("per_layer_config".to_string(), Value::Object(per_layer));
        cfg
    }

    #[test]
    fn gemma4_per_layer_config_matches_legacy_kv_size() {
        let legacy = est(&gemma4_31b_text(), 8192);
        let per_layer = est(&gemma4_31b_per_layer_text(), 8192);
        assert_eq!(per_layer.total_bytes, legacy.total_bytes);
        assert_eq!(
            per_layer.marginal_bytes_per_token,
            legacy.marginal_bytes_per_token
        );
        assert_eq!(per_layer.marginal_bytes_per_token, 10 * 2 * 4 * 512 * FP16);
        assert_eq!(per_layer.detail, legacy.detail);

        // A block the loader would reject does not fail the preflight: the
        // estimate is the one the config had before the block was read.
        let mut rejected = gemma4_31b_per_layer_text();
        rejected["text_config"]["per_layer_config"]["00"] = json!({"head_dim": 512});
        let mut without = gemma4_31b_per_layer_text();
        without["text_config"]
            .as_object_mut()
            .expect("text_config")
            .remove("per_layer_config");
        assert_eq!(
            est(&rejected, 8192).total_bytes,
            est(&without, 8192).total_bytes
        );
    }

    #[test]
    fn unwindowed_estimate_sizes_every_layer_at_the_full_context() {
        let cfg = gemma4_31b_text();
        let e = estimate_kv_arch_unwindowed_from_config(&cfg, 3328, KVCacheMode::Fp16, 1)
            .expect("estimate");
        // Per token: 50 x 16 x 256 x 2 + 10 x 4 x 512 x 2 elements, bf16.
        let per_token = (50 * 2 * 16 * 256 + 10 * 2 * 4 * 512) * FP16;
        assert_eq!(per_token, 901_120);
        assert_eq!(e.total_bytes, per_token * 3328);
        // Measured on the real checkpoint: a 3289-token boundary snapshot is
        // 2_966_980_240 bytes. The estimate at the next 256 step is within 2%.
        let measured_per_token = 2_966_980_240f64 / 3289.0;
        assert!((measured_per_token / per_token as f64 - 1.0).abs() < 0.02);
        // The architecture line still describes the windows.
        assert_eq!(e.detail, est(&cfg, 3328).detail);
    }

    /// Gemma 4 12B's text config: 40 sliding layers at 8 x 256 (320 KiB/tok,
    /// window 1024) and 8 global layers at 4 x 512.
    fn gemma4_12b_text() -> Value {
        let mut layer_types = Vec::new();
        for i in 0..48 {
            layer_types.push(if (i + 1) % 6 == 0 {
                "full_attention"
            } else {
                "sliding_attention"
            });
        }
        json!({
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 48,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 1024,
                "layer_types": layer_types,
            },
        })
    }

    #[test]
    fn swa_full_sliding_kv_estimates_pin_gemma4_12b_at_8k_32k_128k() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * 1024 * 1024;
        let cfg = gemma4_12b_text();

        // 8k: 320 MiB windowed vs 2.5 GiB full.
        let est_8k = estimate_sliding_kv_from_config(&cfg, 8192, KVCacheMode::Fp16, 1)
            .expect("gemma-4-12b has sliding layers");
        assert_eq!(est_8k.windowed_bytes, 320 * MIB);
        assert_eq!(est_8k.full_bytes, 2_560 * MIB); // 2.5 GiB

        let log_line = format_swa_full_startup_log(8192, &est_8k);
        assert!(log_line.contains("2.50 GiB"), "{log_line}");
        assert!(log_line.contains("320.0 MiB"), "{log_line}");
        assert!(log_line.contains("--swa-full"), "{log_line}");

        // 32k: 320 MiB windowed vs 10 GiB full; 128k: 320 MiB vs 40 GiB.
        let est_32k =
            estimate_sliding_kv_from_config(&cfg, 32_768, KVCacheMode::Fp16, 1).expect("32k");
        assert_eq!(est_32k.windowed_bytes, 320 * MIB);
        assert_eq!(est_32k.full_bytes, 10 * GIB);

        let est_128k =
            estimate_sliding_kv_from_config(&cfg, 131_072, KVCacheMode::Fp16, 1).expect("128k");
        assert_eq!(est_128k.windowed_bytes, 320 * MIB);
        assert_eq!(est_128k.full_bytes, 40 * GIB);

        // `KvSizing::with_swa_full(true)` feeds the full-size total into the
        // standard estimator used by preflight and `--ctx-size` admission.
        let swa_total = estimate_kv_arch_from_config(
            &cfg,
            8192,
            KvSizing::uniform(KVCacheMode::Fp16).with_swa_full(true),
            1,
        )
        .expect("swa_full estimate");
        assert_eq!(swa_total.total_bytes, est_8k.total_full_bytes);
        assert_eq!(swa_total.sliding_bytes, 2_560 * MIB);
    }

    #[test]
    fn mla_v3_uses_compressed_latent() {
        let cfg = json!({
            "model_type": "deepseek_v3",
            "num_hidden_layers": 4,
            "num_attention_heads": 128,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "head_dim": 128,
        });
        let e = est(&cfg, 4096);
        assert_eq!(e.kind, KvArchKind::MlaCompressed);
        // Compressed: (512 + 64) per token per layer, shared across heads.
        let elems = 512 + 64;
        assert_eq!(e.total_bytes, 4 * elems * 4096 * FP16);
        // Far below the naive per-head formula.
        let naive = 4u64 * 2 * 128 * 128 * 4096 * FP16;
        assert!(e.total_bytes < naive / 10);
    }

    /// A vendor Youtu-LLM export labels itself `youtu`, which neither contains
    /// `v3` nor used to be a latent-pair family, so it was sized as decompressed
    /// per-head K/V. `DeepSeekV3Attention` caches the latent pair (#3159).
    #[test]
    fn youtu_family_sizes_the_latent_pair() {
        for (top, text_mt) in [
            ("youtu", None),
            ("youtu_llm", None),
            ("youtu_vl", None),
            ("youtu_vl", Some("youtu_vl")),
            ("kimi_vl", None),
            ("kimi_k25", None),
        ] {
            let mut cfg = json!({
                "model_type": top,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "qk_nope_head_dim": 128,
                "v_head_dim": 128,
            });
            if let Some(mt) = text_mt {
                // Upstream's youtu_vl `TextConfig` defaults to `youtu_vl`.
                let inner = cfg.clone();
                cfg = json!({"model_type": top, "text_config": inner});
                cfg["text_config"]["model_type"] = json!(mt);
            }
            let e = est(&cfg, 2048);
            assert_eq!(e.kind, KvArchKind::MlaCompressed, "{top} {text_mt:?}");
            assert_eq!(e.total_bytes, 4 * (512 + 64) * 2048 * FP16, "{top}");
        }
    }

    fn deepseek_v2_lite_cfg() -> Value {
        json!({
            "model_type": "deepseek_v2",
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
        })
    }

    fn est_v2(cfg: &Value, ctx: u64, mode: KVCacheMode, absorbed: bool) -> KvArchEstimate {
        let latent = deepseek_v2_latent_layout(absorbed, mode);
        estimate_kv_arch_inner(cfg, ctx, mode.into(), 1, true, latent).expect("estimate")
    }

    /// Every mode `MlaLatentCache::supports` refuses, so `DeepseekV2::forward`
    /// keeps decompressed per-head K/V for it even with absorption on.
    const V2_DECLINING_MODES: [KVCacheMode; 4] = [
        KVCacheMode::Turbo4Asym,
        KVCacheMode::Turbo3Asym,
        KVCacheMode::Turbo4,
        KVCacheMode::Turbo4Delegated,
    ];

    #[test]
    fn mla_v2_uses_decompressed_per_head_without_absorption() {
        let e = est_v2(&deepseek_v2_lite_cfg(), 2048, KVCacheMode::Fp16, false);
        assert_eq!(e.kind, KvArchKind::MlaDecompressed);
        // num_heads × (qk_nope + qk_rope + v_head_dim) = 16 × (128+64+128).
        let elems = 16 * (128 + 64 + 128);
        assert_eq!(e.total_bytes, 4 * elems * 2048 * FP16);
        assert_eq!(e.marginal_bytes_per_token, 4 * 10240);
    }

    #[test]
    fn mla_v2_sizes_the_latent_when_absorbed() {
        let e = est_v2(&deepseek_v2_lite_cfg(), 2048, KVCacheMode::Fp16, true);
        assert_eq!(e.kind, KvArchKind::MlaCompressed);
        // kv_lora_rank + qk_rope_head_dim = 576 elems, 1152 bytes per token per
        // layer: the figure the loader reports and `mla::latent_bytes_per_token`
        // computes, against 10240 decompressed (8.9x).
        let elems = 512 + 64;
        assert_eq!(e.total_bytes, 4 * elems * 2048 * FP16);
        assert_eq!(e.marginal_bytes_per_token, 4 * 1152);
    }

    #[test]
    fn mla_v2_quantized_latent_uses_the_affine_rate_when_absorbed() {
        // #3155: packed latent + group scales and biases + FP16 rope stream,
        // 672 bytes per token per layer on V2-Lite, the rate the runtime
        // caches allocate (`mla::quant_latent_tests`).
        let e = est_v2(&deepseek_v2_lite_cfg(), 2048, KVCacheMode::Int8, true);
        assert_eq!(e.kind, KvArchKind::MlaCompressed);
        assert_eq!(e.marginal_bytes_per_token, 4 * 672);
        assert_eq!(e.total_bytes, 4 * 672 * 2048);
        assert!(e.detail.contains("affine-quantized"), "{}", e.detail);
        assert_eq!(
            mlxcel_core::mla::quantized_latent_bytes_per_token(512, 64, 8, 64),
            672
        );
    }

    #[test]
    fn mla_v2_quantized_latent_with_an_fp16_last_layer() {
        // `--kv-bits 8` with `--kv-skip-last-layer`: three quantized latent
        // layers and one FP16 latent layer (1152 bytes per token).
        let sizing = KvSizing {
            mode: KVCacheMode::Int8,
            fp16_last_layer: true,
            swa_full: false,
        };
        let e = estimate_kv_arch_inner(&deepseek_v2_lite_cfg(), 2048, sizing, 1, true, true)
            .expect("estimate");
        assert_eq!(e.marginal_bytes_per_token, 3 * 672 + 1152);
        assert_eq!(e.total_bytes, (3 * 672 + 1152) * 2048);
    }

    #[test]
    fn mla_v2_int8_without_absorption_sizes_decompressed_int8() {
        // No latent to quantize: per-head INT8.
        let e = est_v2(&deepseek_v2_lite_cfg(), 2048, KVCacheMode::Int8, false);
        assert_eq!(e.kind, KvArchKind::MlaDecompressed);
        let elems = 16 * (128 + 64 + 128);
        assert_eq!(e.total_bytes, 4 * elems * 2048);
    }

    #[test]
    fn a_rank_that_is_not_whole_groups_sizes_decompressed_int8() {
        // The runtime declines the quantized latent for such a rank
        // (`MlaLatentCache::supports`) and stores per-head INT8 K/V, so
        // `kv_arch` sizes that layout rather than the latent.
        let mut cfg = deepseek_v2_lite_cfg();
        cfg["kv_lora_rank"] = json!(96);
        let e = est_v2(&cfg, 2048, KVCacheMode::Int8, true);
        assert_eq!(e.kind, KvArchKind::MlaDecompressed, "{}", e.detail);
        assert!(!e.detail.contains("affine-quantized"), "{}", e.detail);
        assert_eq!(e.marginal_bytes_per_token, 4 * 16 * (128 + 64 + 128));
        // FP16 still caches the fp16 latent at that rank.
        let fp16 = est_v2(&cfg, 2048, KVCacheMode::Fp16, true);
        assert_eq!(fp16.kind, KvArchKind::MlaCompressed);
    }

    #[test]
    fn a_hostile_rank_saturates_the_quantized_latent_rate() {
        // `kv_lora_rank` comes from an untrusted `config.json`. A whole-group
        // rank large enough to overflow the byte product must saturate (an
        // overestimate) rather than wrap to a small rate or panic.
        let mut cfg = deepseek_v2_lite_cfg();
        cfg["kv_lora_rank"] = json!(1u64 << 62);
        let e = est_v2(&cfg, 2048, KVCacheMode::Int8, true);
        assert_eq!(e.kind, KvArchKind::MlaCompressed, "{}", e.detail);
        assert_eq!(e.marginal_bytes_per_token, u64::MAX);
        assert_eq!(e.total_bytes, u64::MAX);
    }

    /// DeepSeek-VL2 wraps a DeepSeek V2 decoder under `language_config`, which
    /// omits `model_type`. It is sized as that decoder, so it takes the same
    /// latent, quantized-latent and decompressed rates as `deepseek_v2`.
    #[test]
    fn deepseek_vl2_is_sized_as_its_deepseek_v2_decoder() {
        let mut language = deepseek_v2_lite_cfg();
        language
            .as_object_mut()
            .expect("object")
            .remove("model_type");
        let cfg = json!({ "model_type": "deepseek_vl_v2", "language_config": language });
        let fp16 = est_v2(&cfg, 2048, KVCacheMode::Fp16, true);
        assert_eq!(fp16.kind, KvArchKind::MlaCompressed);
        assert_eq!(fp16.marginal_bytes_per_token, 4 * 1152);
        let int8 = est_v2(&cfg, 2048, KVCacheMode::Int8, true);
        assert_eq!(int8.kind, KvArchKind::MlaCompressed);
        assert_eq!(int8.marginal_bytes_per_token, 4 * 672);
        let turbo = est_v2(&cfg, 2048, KVCacheMode::Turbo4Asym, true);
        assert_eq!(turbo.kind, KvArchKind::MlaDecompressed);
        let int8_off = est_v2(&cfg, 2048, KVCacheMode::Int8, false);
        assert_eq!(int8_off.kind, KvArchKind::MlaDecompressed);
    }

    #[test]
    fn latent_pair_families_do_not_take_the_quantized_latent_rate() {
        // A latent-pair family outside `mla::QUANTIZED_LATENT_FAMILIES` still
        // resolves int8 to fp16 at startup (the `deepseek_v3` families take
        // the rate since #3160, `kv_arch_latent_pair_tests`).
        let Some(family) = mlxcel_core::mla::MLA_LATENT_CACHE_FAMILIES
            .iter()
            .find(|family| !mlxcel_core::mla::stores_quantized_latent_pair(family))
        else {
            return;
        };
        let mut cfg = deepseek_v2_lite_cfg();
        cfg["model_type"] = json!(family);
        let e = estimate_kv_arch_inner(&cfg, 2048, KVCacheMode::Int8.into(), 1, true, true)
            .expect("estimate");
        assert_eq!(e.marginal_bytes_per_token, 4 * 576);
        assert!(!e.detail.contains("affine-quantized"), "{}", e.detail);
    }

    #[test]
    fn mla_v2_every_turbo_mode_declines_the_latent() {
        // #3153: a Turbo cache was sized as the 576-element latent while the
        // run stored the 5120-element decompressed rows (8.9x undercount).
        // Turbo keeps the FP16 element width (overestimates, safe).
        for mode in V2_DECLINING_MODES {
            let e = est_v2(&deepseek_v2_lite_cfg(), 2048, mode, true);
            assert_eq!(e.kind, KvArchKind::MlaDecompressed, "{mode}");
            assert_eq!(e.marginal_bytes_per_token, 4 * 5120 * FP16, "{mode}");
        }
    }

    #[test]
    fn mla_v2_latent_layout_rule() {
        for mode in [KVCacheMode::Fp16, KVCacheMode::Int8] {
            assert!(deepseek_v2_latent_layout(true, mode), "{mode}");
            assert!(!deepseek_v2_latent_layout(false, mode), "{mode}");
        }
        for mode in V2_DECLINING_MODES {
            assert!(!deepseek_v2_latent_layout(true, mode), "{mode}");
            assert!(!deepseek_v2_latent_layout(false, mode), "{mode}");
        }
    }

    #[test]
    fn public_estimate_follows_the_process_absorption_decision() {
        let e = est(&deepseek_v2_lite_cfg(), 2048);
        let absorbed = mlxcel_core::mla::absorbed_enabled();
        let expected = if absorbed {
            KvArchKind::MlaCompressed
        } else {
            KvArchKind::MlaDecompressed
        };
        assert_eq!(e.kind, expected);
        // A declining mode never takes the latent, whatever the process
        // decided.
        for mode in V2_DECLINING_MODES {
            let declined = estimate_kv_arch_from_config(&deepseek_v2_lite_cfg(), 2048, mode, 1)
                .expect("estimate");
            assert_eq!(declined.kind, KvArchKind::MlaDecompressed, "{mode}");
        }
        // Without absorption FP16 and a Turbo mode build the same decompressed
        // cache, so they size the same; with it, Turbo is the larger.
        let turbo =
            estimate_kv_arch_from_config(&deepseek_v2_lite_cfg(), 2048, KVCacheMode::Turbo4Asym, 1)
                .expect("estimate");
        if absorbed {
            assert!(turbo.total_bytes > e.total_bytes);
        } else {
            assert_eq!(turbo.total_bytes, e.total_bytes);
        }
    }

    #[test]
    fn latent_pair_families_size_the_latent() {
        for family in ["glm4_moe_lite", "kimi_linear", "kimi_k2"] {
            let mut cfg = deepseek_v2_lite_cfg();
            cfg["model_type"] = json!(family);
            // Absorption is a V2-only switch; these families always cache the
            // latent pair.
            let e = est_v2(&cfg, 2048, KVCacheMode::Fp16, false);
            assert_eq!(e.kind, KvArchKind::MlaCompressed, "{family}");
            assert_eq!(e.total_bytes, 4 * (512 + 64) * 2048 * FP16, "{family}");
        }
    }

    /// Raon-1 mini caches the latent pair in its seven MLA layers only; the
    /// 18 `rda_config.rda_layers` hold recurrent state (#3225).
    #[test]
    fn raon1_mini_sizes_the_latent_in_its_mla_layers_only() {
        let cfg = json!({
            "model_type": "raon1_mini",
            "num_hidden_layers": 25,
            "num_attention_heads": 40,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
            "rda_config": {
                "rda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23],
                "mla_layers": [4, 8, 12, 16, 20, 24, 25],
            },
        });
        let e = est_v2(&cfg, 2048, KVCacheMode::Fp16, false);
        assert_eq!(e.kind, KvArchKind::MlaCompressed);
        assert_eq!(e.total_bytes, 7 * (512 + 64) * 2048 * FP16);
    }

    #[test]
    fn jamba_counts_only_attention_layers() {
        // attn_layer_period = 4 → attention at i = 0,4,8,12 of 16 layers.
        let cfg = json!({
            "model_type": "jamba",
            "num_hidden_layers": 16,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "attn_layer_period": 4,
            "attn_layer_offset": 0,
        });
        let e = est(&cfg, 4096);
        assert_eq!(e.kind, KvArchKind::Hybrid);
        let n_attn = 4; // i in {0,4,8,12}
        let elems = 2 * 8 * 64;
        assert_eq!(e.total_bytes, n_attn * elems * 4096 * FP16);
    }

    #[test]
    fn layers_block_type_array_counts_attention() {
        let cfg = json!({
            "model_type": "jamba",
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "layers_block_type": ["mamba", "attention", "mamba", "mamba"],
        });
        let e = est(&cfg, 1024);
        assert_eq!(e.kind, KvArchKind::Hybrid);
        let elems = 2 * 2 * 64;
        assert_eq!(e.total_bytes, elems * 1024 * FP16);
    }

    #[test]
    fn nemotron_h_pattern_counts_star_layers() {
        let cfg = json!({
            "model_type": "nemotron_h",
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "hybrid_override_pattern": "M*M-M*M-",
        });
        let e = est(&cfg, 2048);
        assert_eq!(e.kind, KvArchKind::Hybrid);
        let n_attn = 2; // two '*'
        let elems = 2 * 8 * 64;
        assert_eq!(e.total_bytes, n_attn * elems * 2048 * FP16);
    }

    /// A Nemotron-H `config.json` on disk carries `Infinity`, which serde
    /// rejects; the file is sanitized the way the model loader does it, so
    /// the estimate is available (#2445).
    #[test]
    fn a_config_file_with_infinity_still_estimates() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "nemotron_h", "num_attention_heads": 8,
                "num_key_value_heads": 8, "head_dim": 64,
                "time_step_limit": [0.0, Infinity],
                "layer_types": ["mamba", "attention", "moe", "attention"]}"#,
        )
        .unwrap();
        let e = estimate_kv_arch(dir.path(), 2048, KVCacheMode::Fp16, 1).expect("estimate");
        assert_eq!(e.kind, KvArchKind::Hybrid);
        assert_eq!(e.total_bytes, 2 * (2 * 8 * 64) * 2048 * FP16);
    }

    /// A transformers 5 Nemotron-H config describes its stack only through
    /// `layer_types`, with no layer count (#2445). It must estimate the same
    /// as the equivalent `hybrid_override_pattern` config, with
    /// `linear_attention` counted as the `M` layer it is. The same names in
    /// `layers_block_type` alongside a layer count go through the model's
    /// table too.
    #[test]
    fn nemotron_h_layer_types_match_the_equivalent_pattern() {
        let pattern = json!({
            "model_type": "nemotron_h",
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "hybrid_override_pattern": "M*M-E*M-",
        });
        let names = json!([
            "mamba",
            "attention",
            "linear_attention",
            "mlp",
            "moe",
            "full_attention",
            "conv",
            "mlp",
        ]);
        let layer_types = json!({
            "model_type": "nemotron_h",
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "layer_types": names,
        });
        let block_type = json!({
            "model_type": "nemotron_h",
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "layers_block_type": names,
        });
        let expected = est(&pattern, 2048);
        assert_eq!(expected.kind, KvArchKind::Hybrid);
        assert_eq!(expected.total_bytes, 2 * (2 * 8 * 64) * 2048 * FP16);
        for cfg in [&layer_types, &block_type] {
            let e = est(cfg, 2048);
            assert_eq!(e.kind, KvArchKind::Hybrid, "{cfg}");
            assert_eq!(e.total_bytes, expected.total_bytes, "{cfg}");
        }
    }

    #[test]
    fn recurrent_gemma_attention_layers_are_windowed() {
        let cfg = json!({
            "model_type": "recurrent_gemma",
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "block_types": ["recurrent", "recurrent", "attention",
                            "recurrent", "recurrent", "attention"],
            "attention_window_size": 2048,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::Hybrid);
        let n_attn = 2;
        let elems = 2 * 256; // 2 (K+V) × 1 kv_head × 256 head_dim
        // Windowed at 2048, not 8192.
        assert_eq!(e.total_bytes, n_attn * elems * 2048 * FP16);
        // Windowed attention contributes nothing to the steady-state margin.
        assert_eq!(e.marginal_bytes_per_token, 0);
    }

    #[test]
    fn qwen3_next_interval_with_mlp_only() {
        // full_attention_interval = 4 → attention at i where (i+1)%4==0:
        // i = 3, 7 of 8 layers; mlp_only excludes i=7.
        let cfg = json!({
            "model_type": "qwen3_next",
            "num_hidden_layers": 8,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "full_attention_interval": 4,
            "mlp_only_layers": [7],
        });
        let e = est(&cfg, 4096);
        assert_eq!(e.kind, KvArchKind::Hybrid);
        let n_attn = 1; // i=3 only (7 excluded)
        let elems = 2 * 2 * 128;
        assert_eq!(e.total_bytes, n_attn * elems * 4096 * FP16);
    }

    #[test]
    fn pure_ssm_has_zero_kv() {
        for mt in ["mamba", "mamba2"] {
            let cfg = json!({
                "model_type": mt,
                "num_hidden_layers": 48,
                "hidden_size": 2048,
                "state_size": 16,
            });
            let e = est(&cfg, 8192);
            assert_eq!(e.kind, KvArchKind::PureSsm);
            assert_eq!(e.total_bytes, 0);
            assert_eq!(e.marginal_bytes_per_token, 0);
        }
    }

    #[test]
    fn z1t_attention_free_has_zero_kv() {
        // Without the classification, the missing head count made the flat
        // formula charge 196608 bytes per token on Z1T-0 (#2364).
        let cfg = json!({
            "model_type": "z1t",
            "vocab_size": 50257,
            "hidden_size": 12288,
            "num_hidden_layers": 4,
            "aft_heads": 4,
            "aft_ksize": 4,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::PureSsm);
        assert_eq!(e.total_bytes, 0);
        assert_eq!(e.marginal_bytes_per_token, 0);
    }

    #[test]
    fn int8_halves_every_arch() {
        let cfg = json!({
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 1024,
            "sliding_window_pattern": 4,
        });
        let fp16 = estimate_kv_arch_from_config(&cfg, 8192, KVCacheMode::Fp16, 1).unwrap();
        let int8 = estimate_kv_arch_from_config(&cfg, 8192, KVCacheMode::Int8, 1).unwrap();
        assert_eq!(int8.total_bytes * 2, fp16.total_bytes);
    }

    #[test]
    fn batch_scales_linearly() {
        let cfg = json!({
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
        });
        let b1 = estimate_kv_arch_from_config(&cfg, 4096, KVCacheMode::Fp16, 1).unwrap();
        let b4 = estimate_kv_arch_from_config(&cfg, 4096, KVCacheMode::Fp16, 4).unwrap();
        assert_eq!(b4.total_bytes, b1.total_bytes * 4);
    }

    #[test]
    fn nemotron_parse_v35_sizes_both_decoder_layouts() {
        for (family, key) in [
            ("nemotron_parse", "decoder"),
            ("nemotron_parse_v3_5", "text_config"),
        ] {
            let cfg = json!({"model_type":family,"architectures":["RadioMBartPrefixForCausalLM"],
                 key:{"d_model":32,"decoder_layers":2,"decoder_attention_heads":4,"self_attention_kv_heads":2}});
            let e = est(&cfg, 1024);
            assert_eq!(e.kind, KvArchKind::Standard);
            assert_eq!(e.total_bytes, 2 * 2 * 2 * 8 * 1024 * FP16);
        }
    }

    #[test]
    fn vlm_text_config_is_used() {
        let cfg = json!({
            "model_type": "some_vlm",
            "text_config": {
                "model_type": "llama",
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 64,
            }
        });
        let e = est(&cfg, 1024);
        assert_eq!(e.kind, KvArchKind::Standard);
        assert_eq!(e.total_bytes, 4 * 2 * 2 * 64 * 1024 * FP16);
    }

    #[test]
    fn missing_architecture_fields_returns_none() {
        let cfg = json!({ "vocab_size": 32000 });
        assert!(estimate_kv_arch_from_config(&cfg, 4096, KVCacheMode::Fp16, 1).is_none());
    }

    // ── OpenAI-era field naming: GPT-2 / GPT-BigCode (#927) ──────────────────

    /// `models/gpt2` verbatim: `n_layer` / `n_embd` / `n_head`, no
    /// `multi_query`, so plain MHA at head_dim 64.
    #[test]
    fn gpt2_n_layer_and_n_embd_classify_as_standard_mha() {
        let cfg = json!({
            "model_type": "gpt2",
            "n_layer": 12,
            "n_head": 12,
            "n_embd": 768,
            "vocab_size": 50257,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::Standard);
        // 12 layers × 2 (K+V) × 12 kv heads × 64 head_dim × 8192 × 2 bytes.
        assert_eq!(e.total_bytes, 12 * 2 * 12 * 64 * 8192 * FP16);
        assert_eq!(e.total_bytes, 301_989_888);
        assert_eq!(e.marginal_bytes_per_token, 36_864);
    }

    /// `models/gpt_bigcode-santacoder` verbatim. The boolean `multi_query`
    /// means ONE shared kv head; falling through to the `num_kv_heads =
    /// num_heads` MHA default would over-reserve by 16x (1.50 GiB).
    #[test]
    fn gpt_bigcode_multi_query_is_one_kv_head() {
        let cfg = json!({
            "model_type": "gpt_bigcode",
            "n_layer": 24,
            "n_head": 16,
            "n_embd": 2048,
            "n_inner": 8192,
            "multi_query": true,
            "vocab_size": 49280,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::Standard);
        // 24 layers × 2 (K+V) × 1 kv head × 128 head_dim × 8192 × 2 bytes.
        assert_eq!(e.total_bytes, 24 * 2 * 128 * 8192 * FP16);
        assert_eq!(e.total_bytes, 100_663_296);
        assert_eq!(e.marginal_bytes_per_token, 12_288);
        // Explicitly below the alias-only-fix figure, which is the trap.
        let mha_would_be = 24u64 * 2 * 16 * 128 * 8192 * FP16;
        assert_eq!(mha_would_be, 1_610_612_736);
        assert_eq!(e.total_bytes * 16, mha_would_be);
    }

    /// `multi_query: false` must degenerate to `n_head` kv heads, so the
    /// branch cannot silently shrink a non-MQA checkpoint.
    #[test]
    fn gpt_bigcode_multi_query_false_is_full_mha() {
        let cfg = json!({
            "model_type": "gpt_bigcode",
            "n_layer": 24,
            "n_head": 16,
            "n_embd": 2048,
            "multi_query": false,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.kind, KvArchKind::Standard);
        assert_eq!(e.total_bytes, 24 * 2 * 16 * 128 * 8192 * FP16);
    }

    /// A StarCoder-sized head count: the over-reservation the `multi_query`
    /// branch avoids scales with `n_head`, so it is 48x here, not 16x.
    #[test]
    fn gpt_bigcode_over_reservation_scales_with_n_head() {
        let cfg = json!({
            "model_type": "gpt_bigcode",
            "n_layer": 40,
            "n_head": 48,
            "n_embd": 6144,
            "multi_query": true,
        });
        let e = est(&cfg, 8192);
        assert_eq!(e.total_bytes, 40 * 2 * 128 * 8192 * FP16);
        let mha_would_be = 40u64 * 2 * 48 * 128 * 8192 * FP16;
        assert_eq!(e.total_bytes * 48, mha_would_be);
    }

    /// An explicit numeric kv-head field outranks the boolean, so a config
    /// carrying both is read the way it states.
    #[test]
    fn numeric_kv_heads_outrank_multi_query_flag() {
        let cfg = json!({
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "multi_query": true,
        });
        let e = est(&cfg, 1024);
        assert_eq!(e.total_bytes, 4 * 2 * 8 * 128 * 1024 * FP16);
    }

    /// The three families verified on real checkpoints in #927 must keep
    /// byte-identical estimates: appending aliases must not move them.
    #[test]
    fn modern_naming_families_are_unchanged() {
        // models/pythia-1b (gpt_neox).
        let pythia = json!({
            "model_type": "gpt_neox",
            "num_hidden_layers": 16,
            "hidden_size": 2048,
            "num_attention_heads": 8,
        });
        assert_eq!(est(&pythia, 8192).total_bytes, 1_073_741_824);

        // models/helium-1-preview-2b-4bit.
        let helium = json!({
            "model_type": "helium",
            "num_hidden_layers": 24,
            "hidden_size": 2560,
            "num_attention_heads": 20,
            "num_key_value_heads": 20,
            "head_dim": 128,
        });
        assert_eq!(est(&helium, 8192).total_bytes, 2_013_265_920);

        // models/ling-lite-1.5 (bailing_moe): the sparse block changes only
        // the FFN, so the attention stack is ordinary GQA.
        let ling = json!({
            "model_type": "bailing_moe",
            "num_hidden_layers": 28,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
        });
        assert_eq!(est(&ling, 8192).total_bytes, 469_762_048);
    }

    #[test]
    fn ctx_rounds_up_to_256() {
        let cfg = json!({
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 1,
        });
        // ctx 100 rounds to 256.
        let e = est(&cfg, 100);
        // 1 layer × 2 (K+V) × 1 kv_head × 1 head_dim × 256 ctx × FP16.
        assert_eq!(e.total_bytes, 2 * 256 * FP16);
    }
}
