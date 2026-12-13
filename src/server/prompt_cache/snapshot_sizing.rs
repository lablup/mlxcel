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

//! Model-aware defaults for the exact-prefix snapshot cache.
//!
//! Snapshot-only families such as Qwen3.8 carry model-owned recurrent state.
//! Their per-entry footprint can exceed the old fixed 512 MiB default, so a
//! single healthy insert followed by LRU enforcement could evict the previous
//! live conversation snapshot and produce a 0% multi-turn hit rate. This module
//! derives a bounded startup default from `config.json`; operator-provided caps
//! still win.

use std::path::Path;

use serde_json::Value;

use crate::execution::config_fields::{
    HEAD_DIM_KEYS, HIDDEN_SIZE_KEYS, LAYER_COUNT_KEYS, NUM_HEADS_KEYS, get_u64, text_config,
};
use crate::execution::kv_arch::{
    KvArchKind, KvSizing, estimate_kv_arch_from_config, estimate_kv_arch_unwindowed_from_config,
    sliding_window_ring_bytes_from_config,
};
use crate::execution::memory_estimate::{QuantHint, estimate_total_memory};

/// Context tokens used when a server context size is not useful or is larger
/// than the snapshot-store sizing target.
pub const MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS: u64 = 8192;
/// Target number of representative snapshots for the implicit default.
pub const MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES: u64 = 6;
/// Target number of representative snapshots when
/// `MLXCEL_PROMPT_CACHE_KEEP_PREVIOUS_TURN` is on (#3035). A conversation
/// normally holds its history-boundary snapshot (and its completion snapshot
/// when one is stored), and from its background warm-up until the next turn
/// also the next turn's history prefix, kept beside the boundary it extends
/// so a retry of the turn still restores that one (#3467). The switch keeps
/// one more through each turn, the previous turn's restore source, so the
/// same number of conversations needs half as many entries again.
pub const MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES_KEEP_PREVIOUS_TURN: u64 =
    MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES * 3 / 2;

/// Representative-entry target for the implicit snapshot budget.
#[must_use]
pub fn model_aware_snapshot_target_entries(keep_previous_turn: bool) -> u64 {
    if keep_previous_turn {
        MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES_KEEP_PREVIOUS_TURN
    } else {
        MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES
    }
}
/// Fraction of the memory left after the model's own estimated footprint
/// (weights, KV at the representative length, runtime headroom) available to
/// the implicit snapshot-cache raise. This keeps a metadata-derived default from
/// consuming most of a constrained machine while explicit operator caps remain
/// authoritative.
pub const MODEL_AWARE_SNAPSHOT_AVAILABLE_MEMORY_DENOMINATOR: u64 = 4;
/// The one-entry floor may use up to this fraction of available memory.
///
/// Below one representative entry the store rejects every snapshot of that
/// size as "cannot fit even alone", which is a 0% hit rate, not a smaller
/// cache. The floor keeps one entry whenever it takes no more than half of
/// what is free; a host tighter than that keeps the quarter ceiling.
pub const MODEL_AWARE_SNAPSHOT_FLOOR_MEMORY_DENOMINATOR: u64 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotCapacityRecommendation {
    pub capacity_bytes: usize,
    pub entry_bytes: usize,
    pub representative_tokens: u64,
    pub kv_bytes_at_representative_tokens: usize,
    pub fixed_state_bytes: usize,
    pub available_ceiling_bytes: Option<usize>,
    pub target_entries: u64,
    pub architecture: String,
}

#[must_use]
pub fn recommend_model_snapshot_capacity(
    model_dir: &Path,
    context_size: usize,
    current_capacity_bytes: usize,
    target_entries: u64,
    kv_mode: impl Into<KvSizing>,
) -> Option<SnapshotCapacityRecommendation> {
    let kv_mode: KvSizing = kv_mode.into();
    let config = read_config(model_dir)?;
    recommend_model_snapshot_capacity_from_config_with_entries(
        &config,
        context_size,
        current_capacity_bytes,
        memory_left_after_model(model_dir, representative_tokens(context_size), kv_mode),
        target_entries,
        kv_mode,
    )
}

/// Model-aware default for the KV prompt-cache store (the longest-prefix
/// trie that dense-KV families donate finished sequences into).
///
/// Same shape as the snapshot recommendation, for the same failure: the
/// store's fixed 2 GiB default holds one entry of about 16k tokens on an 8B
/// Llama and far fewer on a 70B, and an entry larger than the whole store is
/// rejected, so every later turn of that conversation reports `cached=0`
/// (measured: Llama 3.1 8B, a 17k-token conversation, 2.24 GB per entry).
/// The entry is sized window-capped, because the KV store receives a
/// sequence at completion, after any sliding layer has wrapped.
///
/// Returns `None` for snapshot-only families, which never donate into this
/// store, and for families without a KV cache.
///
/// `kv_mode` is the mode the scheduler builds each sequence's cache in: it
/// sets the element width, and for DeepSeek V2 whether an entry is the
/// absorbed latent (FP16) or the decompressed per-head K/V (#3153).
#[must_use]
pub fn recommend_model_kv_store_capacity(
    model_dir: &Path,
    context_size: usize,
    current_capacity_bytes: usize,
    kv_mode: impl Into<KvSizing>,
) -> Option<SnapshotCapacityRecommendation> {
    let kv_mode: KvSizing = kv_mode.into();
    let config = read_config(model_dir)?;
    recommend_model_kv_store_capacity_from_config(
        &config,
        context_size,
        current_capacity_bytes,
        memory_left_after_model(model_dir, representative_tokens(context_size), kv_mode),
        kv_mode,
    )
}

#[must_use]
pub fn recommend_model_kv_store_capacity_from_config(
    config: &Value,
    context_size: usize,
    current_capacity_bytes: usize,
    available_memory_bytes: Option<u64>,
    kv_mode: impl Into<KvSizing>,
) -> Option<SnapshotCapacityRecommendation> {
    let config = sizing_config(config);
    let representative_tokens = representative_tokens(context_size);
    let arch = estimate_kv_arch_from_config(config, representative_tokens, kv_mode, 1)?;
    let fixed_state_bytes = recurrent_fixed_state_bytes(config, representative_tokens);
    if matches!(arch.kind, KvArchKind::PureSsm)
        || snapshot_family_is_model_aware(config, arch.kind, fixed_state_bytes)
    {
        return None;
    }
    let entry_bytes = usize::try_from(arch.total_bytes).unwrap_or(usize::MAX);
    if entry_bytes == 0 {
        return None;
    }
    let (capacity_bytes, available_ceiling_bytes) = bounded_capacity(
        entry_bytes,
        MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES,
        current_capacity_bytes,
        available_memory_bytes,
    );
    Some(SnapshotCapacityRecommendation {
        capacity_bytes,
        entry_bytes,
        representative_tokens,
        kv_bytes_at_representative_tokens: entry_bytes,
        fixed_state_bytes: 0,
        available_ceiling_bytes,
        target_entries: MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES,
        architecture: arch.detail,
    })
}

/// The decoder section the sizing reads.
///
/// Nemotron Omni (Nano Omni and Nemotron 3.5 Super VL, `nemotron_h_omni`)
/// nests its Nemotron-H decoder under `llm_config` instead of `text_config`,
/// and the shared [`text_config`] unwraps `llm_config` only for OXR. Read from
/// the wrapper level, the decoder had no layer count, so no model-aware raise
/// applied and the store kept the compiled-in default (issue #3898).
fn sizing_config(config: &Value) -> &Value {
    let omni = config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|mt| {
            crate::models::registry::model_type_keys(crate::models::ModelType::NemotronHNanoOmniVLM)
                .contains(&mt.trim().to_ascii_lowercase().as_str())
        });
    match config.get("llm_config") {
        Some(decoder) if omni && decoder.is_object() && config.get("text_config").is_none() => {
            decoder
        }
        _ => config,
    }
}

fn read_config(model_dir: &Path) -> Option<Value> {
    crate::execution::config_fields::read_sizing_config(model_dir)
}

/// Memory left once the model itself is resident, the budget both stores
/// are sized from.
///
/// `available_bytes` is measured before the weights load, so on a
/// unified-memory host it still counts the weights' own share: a 31B Gemma 4
/// on a 64 GB Mac would otherwise be allowed a quarter of memory the weights
/// already occupy. An unknown budget (`0`) stays `None`; a known one that the
/// model exhausts stays `Some(0)`, which keeps the compiled-in fallback
/// instead of lifting the ceiling.
fn memory_left_after_model(
    model_dir: &Path,
    representative_tokens: u64,
    kv_mode: impl Into<KvSizing>,
) -> Option<u64> {
    let kv_mode: KvSizing = kv_mode.into();
    let estimate = estimate_total_memory(
        model_dir,
        representative_tokens,
        1,
        QuantHint::Default,
        kv_mode,
    );
    (estimate.available_bytes > 0).then(|| estimate.slack_bytes())
}

/// `target_entries` representative entries, clamped to a quarter of the memory left,
/// floored at one entry when that fits in half of it, and never below the
/// current (compiled-in) capacity. Returns the capacity and the ceiling.
fn bounded_capacity(
    entry_bytes: usize,
    target_entries: u64,
    current_capacity_bytes: usize,
    available_memory_bytes: Option<u64>,
) -> (usize, Option<usize>) {
    let target_capacity =
        entry_bytes.saturating_mul(usize::try_from(target_entries).unwrap_or(usize::MAX));
    // A zero ceiling is kept as zero: it means the model leaves no room, and
    // the `max` below then falls back to the compiled-in default rather than
    // treating "no room" as "no limit".
    let available_ceiling_bytes = available_memory_bytes.map(|bytes| {
        bytes
            .checked_div(MODEL_AWARE_SNAPSHOT_AVAILABLE_MEMORY_DENOMINATOR)
            .and_then(|ceiling| usize::try_from(ceiling).ok())
            .unwrap_or(usize::MAX)
    });
    // At least one representative entry when memory allows it; see
    // `MODEL_AWARE_SNAPSHOT_FLOOR_MEMORY_DENOMINATOR`.
    let one_entry_floor = match available_memory_bytes {
        Some(bytes) => {
            let room = bytes
                .checked_div(MODEL_AWARE_SNAPSHOT_FLOOR_MEMORY_DENOMINATOR)
                .and_then(|room| usize::try_from(room).ok())
                .unwrap_or(0);
            if entry_bytes <= room { entry_bytes } else { 0 }
        }
        None => entry_bytes,
    };
    let capacity = available_ceiling_bytes
        .map(|ceiling| target_capacity.min(ceiling))
        .unwrap_or(target_capacity)
        .max(one_entry_floor)
        .max(current_capacity_bytes);
    (capacity, available_ceiling_bytes)
}

#[must_use]
pub fn recommend_model_snapshot_capacity_from_config(
    config: &Value,
    context_size: usize,
    current_capacity_bytes: usize,
    available_memory_bytes: Option<u64>,
    kv_mode: impl Into<KvSizing>,
) -> Option<SnapshotCapacityRecommendation> {
    let kv_mode: KvSizing = kv_mode.into();
    recommend_model_snapshot_capacity_from_config_with_entries(
        config,
        context_size,
        current_capacity_bytes,
        available_memory_bytes,
        MODEL_AWARE_SNAPSHOT_TARGET_ENTRIES,
        kv_mode,
    )
}

/// [`recommend_model_snapshot_capacity_from_config`] with an explicit
/// representative-entry target; see [`model_aware_snapshot_target_entries`].
#[must_use]
pub fn recommend_model_snapshot_capacity_from_config_with_entries(
    config: &Value,
    context_size: usize,
    current_capacity_bytes: usize,
    available_memory_bytes: Option<u64>,
    target_entries: u64,
    kv_mode: impl Into<KvSizing>,
) -> Option<SnapshotCapacityRecommendation> {
    let config = sizing_config(config);
    let representative_tokens = representative_tokens(context_size);
    // Unwindowed on purpose: the history-boundary snapshot is captured right
    // after a prefill forward, before any sliding layer wraps, so a
    // sliding-window family's largest entry holds every layer at full length
    // (Gemma 4 31B: 2.97 GB at 3289 tokens, where the window-capped figure
    // predicts about a third of that). Sizing from the capped figure left the
    // store unable to hold a single entry.
    let arch = estimate_kv_arch_unwindowed_from_config(config, representative_tokens, kv_mode, 1)?;
    let fixed_state_bytes = recurrent_fixed_state_bytes(config, representative_tokens);
    if !snapshot_family_is_model_aware(config, arch.kind, fixed_state_bytes) {
        return None;
    }

    let kv_bytes = usize::try_from(arch.total_bytes).unwrap_or(usize::MAX);
    let entry_bytes = kv_bytes.saturating_add(fixed_state_bytes);
    if entry_bytes == 0 {
        return None;
    }

    let (bounded_capacity, available_ceiling_bytes) = bounded_capacity(
        entry_bytes,
        target_entries,
        current_capacity_bytes,
        available_memory_bytes,
    );

    Some(SnapshotCapacityRecommendation {
        capacity_bytes: bounded_capacity,
        entry_bytes,
        representative_tokens,
        kv_bytes_at_representative_tokens: kv_bytes,
        fixed_state_bytes,
        available_ceiling_bytes,
        target_entries,
        architecture: arch.detail,
    })
}

#[must_use]
pub fn representative_tokens(context_size: usize) -> u64 {
    // `0` is the server's "model default" (no `--ctx-size`), not a zero-token
    // window. Clamping it up to the minimum prefix sized the store for a
    // 32-token snapshot on every default launch, which left the raise far
    // below one real entry.
    if context_size == 0 {
        return MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS;
    }
    let context_size = u64::try_from(context_size).unwrap_or(MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS);
    context_size
        .max(crate::server::prompt_cache::PromptCacheConfig::DEFAULT_MIN_PREFIX_TOKENS as u64)
        .min(MODEL_AWARE_SNAPSHOT_CONTEXT_TOKENS)
}

/// Both `model_type` spellings a checkpoint may carry, lowercased and with a
/// trailing `_text` removed.
///
/// A VLM checkpoint names the wrapper at the top level and the decoder inside
/// `text_config` (`gemma4` / `gemma4_text`, `qwen3_5` / `qwen3_5_text`,
/// `granite4_vision` / `granitemoehybrid`). Reading only the decoder spelling
/// missed every Gemma 4 and Qwen 3.5 VLM checkpoint, which left Gemma 4 on the
/// 512 MiB fallback and zeroed Qwen 3.5's recurrent-state term.
fn model_types(config: &Value) -> Vec<String> {
    let text = text_config(config);
    let mut types = Vec::with_capacity(2);
    for raw in [text.get("model_type"), config.get("model_type")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        let lower = raw.to_ascii_lowercase();
        let normalized = lower.strip_suffix("_text").unwrap_or(&lower).to_string();
        if !types.contains(&normalized) {
            types.push(normalized);
        }
    }
    types
}

/// Whether the config belongs to the `qwen4_exp` family (Qwen3.8-Flash-Next
/// and the `qwen4_moe` aliases), through the one shared alias list.
fn is_qwen4_exp_family(config: &Value) -> bool {
    model_types(config)
        .iter()
        .any(|mt| mlxcel_core::drafter::is_qwen4_exp_family_model_type(mt))
}

fn snapshot_family_is_model_aware(
    config: &Value,
    kind: KvArchKind,
    fixed_state_bytes: usize,
) -> bool {
    if fixed_state_bytes > 0 {
        return true;
    }
    if matches!(kind, KvArchKind::Hybrid | KvArchKind::PureSsm) {
        return true;
    }
    // Families whose server state is model-owned and reused only through
    // snapshots (`supports_snapshot_reuse`). The attention-only ones among
    // them (Gemma 3/4, Llama 4, AFMoE, Kolibri-1, Mellum, Spark-X2.5, Inkling)
    // park a full KV state per entry, which is what outgrows the fixed default
    // on a large checkpoint or a long conversation.
    model_types(config).iter().any(|mt| {
        matches!(
            mt.as_str(),
            "gemma3"
                | "gemma4"
                | "gemma4_unified"
                | "llama4"
                | "afmoe"
                | "kolibri1"
                | "mellum"
                | "spark2_5"
                | "inkling"
                | "inkling_mm_model"
                | "jamba"
                | "falcon_h1"
                | "lfm2"
                | "bailing_moe_linear"
                | "bailing_hybrid"
                | "nemotron_h"
                | "mamba"
                | "mamba2"
                | "granitemoehybrid"
                | "muse_glimmer"
                | "plamo2"
        )
    })
}

/// Representative turn-boundary state checkpoints the implicit checkpoint
/// budget holds (issue #3047). A conversation stores one per turn, so this is
/// about a dozen turns of one long conversation, or the last few turns of
/// several, before the checkpoints' own LRU drops the oldest.
pub const MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES: u64 = 12;
/// Fraction of the memory left after the model that the implicit checkpoint
/// budget may use. Half of the snapshot store's quarter, since this budget
/// comes on top of it.
pub const MODEL_AWARE_STATE_CHECKPOINT_AVAILABLE_MEMORY_DENOMINATOR: u64 = 8;

/// Model-aware default for the turn-boundary state checkpoint budget (issue
/// #3047): [`MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES`] checkpoints,
/// clamped to an eighth of the memory left after the model.
///
/// Returns `None` for families whose snapshots carry no recurrent state,
/// unless `ring_checkpoints` asks for the sliding-window families' ring-only
/// checkpoints (`--ctx-checkpoints N > 0`, issue #3255), which
/// [`recommend_ring_checkpoint_capacity_from_config`] sizes.
#[must_use]
pub fn recommend_state_checkpoint_capacity(
    model_dir: &Path,
    context_size: usize,
    kv_mode: impl Into<KvSizing>,
    ring_checkpoints: bool,
    prefill_chunk_size: usize,
) -> Option<SnapshotCapacityRecommendation> {
    let kv_mode: KvSizing = kv_mode.into();
    let config = read_config(model_dir)?;
    let representative = representative_tokens(context_size);
    let available = memory_left_after_model(model_dir, representative, kv_mode);
    // The piece that ends at a history boundary is at most one prefill
    // chunk; unchunked prefill (`0`) forwards the whole prompt at once.
    let piece_tokens = match prefill_chunk_size {
        0 => representative,
        chunk => chunk as u64,
    };
    recommend_state_checkpoint_capacity_from_config(&config, available).or_else(|| {
        ring_checkpoints
            .then(|| {
                recommend_ring_checkpoint_capacity_from_config(
                    &config,
                    kv_mode,
                    piece_tokens,
                    available,
                )
            })
            .flatten()
    })
}

#[must_use]
pub fn recommend_state_checkpoint_capacity_from_config(
    config: &Value,
    available_memory_bytes: Option<u64>,
) -> Option<SnapshotCapacityRecommendation> {
    let config = sizing_config(config);
    let entry_bytes = state_checkpoint_bytes(config);
    if entry_bytes == 0 {
        return None;
    }
    Some(checkpoint_budget(
        config,
        entry_bytes,
        available_memory_bytes,
    ))
}

/// Families whose turn-boundary state checkpoint is the sliding rings alone
/// (issue #3255): the model implements `state_checkpoint_from_snapshot` by
/// keeping only its rotating caches. Gemma 4 checkpoints also ship as
/// `gemma4_unified`, served by the same text model.
fn ring_checkpoint_family(config: &Value) -> bool {
    model_types(config).iter().any(|mt| {
        matches!(
            mt.as_str(),
            "gemma3" | "gemma4" | "gemma4_unified" | "afmoe"
        )
    })
}

/// Whether the model at `model_dir` stores ring-only state checkpoints
/// (issue #3255).
#[must_use]
pub fn model_stores_ring_checkpoints(model_dir: &Path) -> bool {
    read_config(model_dir).is_some_and(|config| ring_checkpoint_family(&config))
}

/// Model-aware budget for ring-only state checkpoints (issue #3255): one
/// checkpoint is every sliding layer's ring as a prefill piece of
/// `piece_tokens` leaves it, `window - 1 + piece_tokens` rows
/// ([`sliding_window_ring_bytes_from_config`]), and the budget holds
/// [`MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES`] of them under the same
/// memory ceiling as the hybrid families' checkpoints.
///
/// Returns `None` for a family that does not store ring checkpoints and for a
/// quantized KV mode, whose caches cannot be snapshotted.
#[must_use]
pub fn recommend_ring_checkpoint_capacity_from_config(
    config: &Value,
    kv_mode: impl Into<KvSizing>,
    piece_tokens: u64,
    available_memory_bytes: Option<u64>,
) -> Option<SnapshotCapacityRecommendation> {
    let kv_mode: KvSizing = kv_mode.into();
    let config = sizing_config(config);
    if !ring_checkpoint_family(config) || kv_mode.mode != mlxcel_core::cache::KVCacheMode::Fp16 {
        return None;
    }
    let entry_bytes = usize::try_from(sliding_window_ring_bytes_from_config(
        config,
        kv_mode,
        piece_tokens,
    )?)
    .unwrap_or(usize::MAX);
    Some(checkpoint_budget(
        config,
        entry_bytes,
        available_memory_bytes,
    ))
}

/// [`MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES`] checkpoints of
/// `entry_bytes`, clamped to an eighth of the memory left after the model.
fn checkpoint_budget(
    config: &Value,
    entry_bytes: usize,
    available_memory_bytes: Option<u64>,
) -> SnapshotCapacityRecommendation {
    let target = entry_bytes.saturating_mul(
        usize::try_from(MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES).unwrap_or(usize::MAX),
    );
    let ceiling = available_memory_bytes.map(|bytes| {
        usize::try_from(bytes / MODEL_AWARE_STATE_CHECKPOINT_AVAILABLE_MEMORY_DENOMINATOR)
            .unwrap_or(usize::MAX)
    });
    let capacity_bytes = ceiling.map_or(target, |ceiling| target.min(ceiling));
    SnapshotCapacityRecommendation {
        capacity_bytes,
        entry_bytes,
        representative_tokens: 0,
        kv_bytes_at_representative_tokens: 0,
        fixed_state_bytes: entry_bytes,
        available_ceiling_bytes: ceiling,
        target_entries: MODEL_AWARE_STATE_CHECKPOINT_TARGET_ENTRIES,
        architecture: model_types(config).join("/"),
    }
}

/// Bytes of one turn-boundary state checkpoint: the recurrent state at its
/// stored dtype (float32), the convolution windows and, for `qwen4_exp`, the
/// PLE window. The attention KV and the QSA index are not part of it.
fn state_checkpoint_bytes(config: &Value) -> usize {
    qwen3_next_checkpoint_bytes(config).saturating_add(qwen4_exp_state_bytes(config, 0))
}

/// [`qwen3_next_fixed_state_bytes`] with the state at float32, which is how
/// the GatedDeltaNet kernels keep it, and the windows at the stream dtype.
fn qwen3_next_checkpoint_bytes(config: &Value) -> usize {
    let bf16 = qwen3_next_fixed_state_bytes(config);
    if bf16 == 0 {
        return 0;
    }
    let text = text_config(config);
    let num_layers = get_u64(text, LAYER_COUNT_KEYS).unwrap_or(0);
    let interval = get_u64(text, &["full_attention_interval"])
        .filter(|v| *v > 0)
        .unwrap_or(1);
    let linear_layers = linear_state_count(config, num_layers, interval);
    let key_head_dim = get_u64(text, &["linear_key_head_dim"])
        .or_else(|| get_u64(text, HEAD_DIM_KEYS))
        .unwrap_or(128);
    let value_head_dim = get_u64(text, &["linear_value_head_dim"]).unwrap_or(key_head_dim);
    let value_heads = get_u64(text, &["linear_num_value_heads"]).unwrap_or(64);
    // The bf16 estimate counted the state at two bytes per element; add the
    // other two.
    let state_elems = value_heads
        .saturating_mul(value_head_dim)
        .saturating_mul(key_head_dim);
    let extra = state_elems.saturating_mul(2).saturating_mul(linear_layers);
    bf16.saturating_add(usize::try_from(extra).unwrap_or(usize::MAX))
}

/// The per-entry state a family carries besides its attention KV.
fn recurrent_fixed_state_bytes(config: &Value, representative_tokens: u64) -> usize {
    let text = text_config(config);
    if text.get("model_type").and_then(Value::as_str) == Some("lfm3") {
        let conv_layers = text
            .get("layer_types")
            .and_then(Value::as_array)
            .map_or(0, |types| {
                types.iter().filter(|t| t.as_str() == Some("conv")).count() as u64
            });
        let taps = get_u64(text, &["conv_L_cache"]).unwrap_or(7);
        // Conv history keeps the activation dtype. Released checkpoints use
        // bf16 (two bytes per element); a float32 stream stores four.
        let stream_bytes = match text
            .get("dtype")
            .or_else(|| text.get("torch_dtype"))
            .and_then(Value::as_str)
        {
            Some("float32" | "fp32" | "f32") => 4,
            _ => 2,
        };
        let bytes = conv_layers
            .saturating_mul(taps.saturating_sub(1))
            .saturating_mul(get_u64(text, HIDDEN_SIZE_KEYS).unwrap_or(2048))
            .saturating_mul(stream_bytes);
        return usize::try_from(bytes).unwrap_or(usize::MAX);
    }
    qwen3_next_fixed_state_bytes(config)
        .saturating_add(qwen4_exp_state_bytes(config, representative_tokens))
        .saturating_add(nemotron_h_mamba_state_bytes(config))
}

/// Bytes of the Mamba-2 state a Nemotron-H snapshot carries besides the
/// attention KV: per Mamba layer, the float32 SSM state
/// (`mamba_num_heads x mamba_head_dim x ssm_state_size`) and the bf16
/// convolution window (`(mamba_num_heads x mamba_head_dim + 2 x n_groups x
/// ssm_state_size) x (conv_kernel - 1)`).
///
/// Without it the store was sized from the few attention layers alone, about
/// 67 MB at 8,192 tokens on Nemotron 3.5 Super VL, while a measured entry is
/// 174 MB at 500 tokens, so the 512 MiB default held three entries and no
/// raise applied (issue #3898).
fn nemotron_h_mamba_state_bytes(config: &Value) -> usize {
    let text = text_config(config);
    if text.get("model_type").and_then(Value::as_str) != Some("nemotron_h") {
        return 0;
    }
    let mamba_layers = match text.get("hybrid_override_pattern").and_then(Value::as_str) {
        Some(pattern) => pattern.chars().filter(|c| *c == 'M').count() as u64,
        None => text
            .get("layers_block_type")
            .or_else(|| text.get("layer_types"))
            .and_then(Value::as_array)
            .map_or(0, |types| {
                types.iter().filter(|t| t.as_str() == Some("mamba")).count() as u64
            }),
    };
    let heads = get_u64(text, &["mamba_num_heads"]).unwrap_or(0);
    let head_dim = get_u64(text, &["mamba_head_dim"]).unwrap_or(0);
    let state = get_u64(text, &["ssm_state_size"]).unwrap_or(0);
    let groups = get_u64(text, &["n_groups"]).unwrap_or(1);
    let taps = get_u64(text, &["conv_kernel"])
        .unwrap_or(4)
        .saturating_sub(1);
    let inner = heads.saturating_mul(head_dim);
    let ssm = inner.saturating_mul(state).saturating_mul(4);
    let conv = inner
        .saturating_add(groups.saturating_mul(state).saturating_mul(2))
        .saturating_mul(taps)
        .saturating_mul(2);
    usize::try_from(mamba_layers.saturating_mul(ssm.saturating_add(conv))).unwrap_or(usize::MAX)
}

/// Bytes of a `qwen4_exp` snapshot other than the attention KV: the fixed
/// GatedDeltaNet state and convolution windows on the linear layers, the PLE
/// window, and the QSA index that grows with the token count.
///
/// Layout is the state table in `src/models/qwen4_exp_snapshot.rs`. The
/// recurrent state is float32; the windows and the QSA keys keep the dtype of
/// the stream they came from, bf16 on every released checkpoint, and the
/// positions are int32.
fn qwen4_exp_state_bytes(config: &Value, representative_tokens: u64) -> usize {
    const FLOAT32: u64 = 4;
    const STREAM: u64 = 2;
    let text = text_config(config);
    if !is_qwen4_exp_family(config) {
        return 0;
    }
    let Some(num_layers) = get_u64(text, LAYER_COUNT_KEYS) else {
        return 0;
    };
    let Some(interval) = get_u64(text, &["full_attention_interval"]).filter(|v| *v > 0) else {
        return 0;
    };
    let attention_layers = num_layers.checked_div(interval).unwrap_or(0);
    let linear_layers = num_layers.saturating_sub(attention_layers);

    let key_heads = get_u64(text, &["linear_num_key_heads"]).unwrap_or(16);
    let value_heads = get_u64(text, &["linear_num_value_heads"]).unwrap_or(48);
    let key_dim = get_u64(text, &["linear_key_head_dim"]).unwrap_or(128);
    let value_dim = get_u64(text, &["linear_value_head_dim"]).unwrap_or(128);
    let kernel = get_u64(text, &["linear_conv_kernel_dim"]).unwrap_or(4);
    let state_bytes = value_heads
        .saturating_mul(value_dim)
        .saturating_mul(key_dim)
        .saturating_mul(FLOAT32);
    let window_bytes = kernel
        .saturating_sub(1)
        .saturating_mul(
            key_heads
                .saturating_mul(key_dim)
                .saturating_mul(2)
                .saturating_add(value_heads.saturating_mul(value_dim)),
        )
        .saturating_mul(STREAM);

    let ple_layers = text
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .map_or(0, |ids| ids.len() as u64);
    let ple_rows = get_u64(text, &["ple_conv_kernel_size"])
        .unwrap_or(4)
        .saturating_sub(1)
        .saturating_mul(get_u64(text, &["ngram_size"]).unwrap_or(3));
    let hidden = get_u64(text, HIDDEN_SIZE_KEYS).unwrap_or(0);
    let ple_bytes = ple_layers
        .saturating_mul(ple_rows)
        .saturating_mul(hidden)
        .saturating_mul(STREAM);

    let index_key_dim = get_u64(text, &["indexer_head_dim"]).unwrap_or(128);
    let ratio = get_u64(text, &["indexer_compress_ratio"])
        .unwrap_or(4)
        .max(1);
    let per_token = index_key_dim
        .saturating_mul(STREAM)
        .saturating_add(index_key_dim.saturating_mul(STREAM).div_ceil(ratio))
        .saturating_add(3 * 4);
    let index_bytes = attention_layers
        .saturating_mul(per_token)
        .saturating_mul(representative_tokens);

    let fixed = linear_layers
        .saturating_mul(state_bytes.saturating_add(window_bytes))
        .saturating_add(ple_bytes);
    usize::try_from(fixed.saturating_add(index_bytes)).unwrap_or(usize::MAX)
}

/// GatedDeltaNet states one sequence holds: one per linear layer, or, for
/// SenseNova-Loop, one per linear visit of its execution plan (42 over 24
/// linear layers on the 9B release, #3217).
fn linear_state_count(config: &Value, num_layers: u64, interval: u64) -> u64 {
    let loop_plan = crate::models::sensenova_loop::is_sensenova_loop_config(config)
        .then(|| crate::models::sensenova_loop::parse_loop_plan(config).ok())
        .flatten();
    let spelled = text_config(config)
        .get("hybrid_override_pattern")
        .and_then(Value::as_str);
    match loop_plan {
        // A visit view spells out every visit, `M` for a linear one.
        None if let Some(pattern) = spelled => {
            pattern.chars().filter(|kind| *kind == 'M').count() as u64
        }
        Some(plan) => plan
            .visit_is_linear
            .iter()
            .filter(|linear| **linear)
            .count() as u64,
        // Layers i in 0..n with (i + 1) % interval != 0, in closed form so a
        // hostile layer count cannot turn sizing into a long loop.
        None => num_layers - num_layers / interval.max(1),
    }
}

fn qwen3_next_fixed_state_bytes(config: &Value) -> usize {
    let text = text_config(config);
    if !model_types(config)
        .iter()
        .any(|mt| matches!(mt.as_str(), "qwen3_next" | "qwen3_5" | "qwen3_5_moe"))
    {
        return 0;
    }
    let Some(num_layers) = get_u64(text, LAYER_COUNT_KEYS) else {
        return 0;
    };
    let Some(interval) = get_u64(text, &["full_attention_interval"]).filter(|v| *v > 0) else {
        return 0;
    };
    let linear_layers = linear_state_count(config, num_layers, interval);
    if linear_layers == 0 {
        return 0;
    }

    let num_heads = get_u64(text, NUM_HEADS_KEYS).unwrap_or(1).max(1);
    let key_head_dim = get_u64(text, &["linear_key_head_dim"])
        .or_else(|| get_u64(text, HEAD_DIM_KEYS))
        .or_else(|| {
            get_u64(text, HIDDEN_SIZE_KEYS).and_then(|hidden| hidden.checked_div(num_heads))
        })
        .unwrap_or(128);
    let value_head_dim = get_u64(text, &["linear_value_head_dim"]).unwrap_or(key_head_dim);
    let linear_num_key_heads = get_u64(text, &["linear_num_key_heads"]).unwrap_or(16);
    let linear_num_value_heads = get_u64(text, &["linear_num_value_heads"]).unwrap_or(64);
    let conv_kernel_dim = get_u64(text, &["linear_conv_kernel_dim"]).unwrap_or(4);

    let value_dim = linear_num_value_heads.saturating_mul(value_head_dim);
    let key_dim = linear_num_key_heads.saturating_mul(key_head_dim);
    let state_elems = value_dim.saturating_mul(key_head_dim);
    let conv_elems = conv_kernel_dim
        .saturating_sub(1)
        .saturating_mul(key_dim.saturating_mul(2).saturating_add(value_dim));
    let bytes_per_layer = state_elems.saturating_add(conv_elems).saturating_mul(2);
    usize::try_from(bytes_per_layer.saturating_mul(linear_layers)).unwrap_or(usize::MAX)
}

#[cfg(test)]
#[path = "snapshot_sizing_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "snapshot_sizing_ring_tests.rs"]
mod ring_tests;
