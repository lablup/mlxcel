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

//! GLM-5 Next (`glm5_next`) state sizing (issue #3880).
//!
//! The stack interleaves KDA linear-attention layers with sparse NoPE MLA
//! layers (`models::glm5_next`). Nothing lives in a `KVCache`: every layer
//! keeps named recurrent slots. Only the sparse layers grow with the context:
//!
//! - every sparse layer keeps a `[1, S, kv_lora_rank]` latent;
//! - a sparse layer that runs its own indexer (`indexer_types` `full`) also
//!   keeps `[1, S / index_kpool, index_head_dim]` pooled keys, plus at most
//!   `index_kpool - 1` pending key and gate rows.
//!
//! Both per-token buffers grow `KV_CACHE_ALLOC_STEP` tokens at a time, which
//! [`super::sum_groups`] already rounds the context to. A KDA layer holds a
//! fixed float32 `[H, D, D]` state and a `[K - 1, 3 * H * D]` conv window in
//! the activation dtype, charged once per sequence like Raon-1's RDA state.
//!
//! Without this arm the config's `kv_lora_rank` sent GLM-5 Next down the
//! DeepSeek-V2 decompressed branch, sizing all 45 layers at 64 per-head K/V
//! rows per token.

use serde_json::Value;

use super::KvGroup;
use crate::models::glm5_next::{Glm5NextMixer, Glm5NextTextConfig};

/// Whether `model_type` (lowercased) is a GLM-5 Next decoder.
pub(super) fn is_glm5_next(model_type: &str) -> bool {
    matches!(model_type, "glm5_next" | "glm5_next_text")
}

/// Bytes of one activation element: 4 for a float32 checkpoint, else 2.
fn act_bytes(text: &Value) -> u64 {
    let dtype = ["dtype", "torch_dtype"]
        .iter()
        .find_map(|k| text.get(*k).and_then(Value::as_str));
    if dtype == Some("float32") { 4 } else { 2 }
}

/// The resolved text config, or `None` when it does not parse.
fn config(text: &Value) -> Option<Glm5NextTextConfig> {
    Glm5NextTextConfig::from_value(text.clone()).ok()
}

/// `(sparse layers with their own indexer, shared sparse layers, KDA layers)`.
fn layer_counts(config: &Glm5NextTextConfig) -> (u64, u64, u64) {
    let (mut full, mut shared, mut linear) = (0, 0, 0);
    for i in 0..config.num_hidden_layers {
        match config.mixer(i) {
            Glm5NextMixer::SparseFull => full += 1,
            Glm5NextMixer::SparseShared => shared += 1,
            Glm5NextMixer::Linear => linear += 1,
        }
    }
    (full, shared, linear)
}

/// Per-token groups of the sparse layers: latent plus pooled key for the
/// indexer layers, latent alone for the shared ones.
pub(super) fn groups(text: &Value) -> Option<Vec<KvGroup>> {
    let config = config(text)?;
    let (full, shared, _) = layer_counts(&config);
    let bytes = act_bytes(text);
    let latent = config.kv_lora_rank as u64;
    let pooled = (config.index_head_dim as u64).div_ceil(config.index_kpool.max(1) as u64);
    let group = |layers: u64, elems: u64| KvGroup {
        layers,
        elems_per_token: elems,
        window: None,
        // The slots hold activation-dtype rows whatever the KV mode is.
        fixed_bytes_per_token: Some(elems.saturating_mul(bytes)),
    };
    Some(
        [
            group(full, latent.saturating_add(pooled)),
            group(shared, latent),
        ]
        .into_iter()
        .filter(|g| g.layers > 0)
        .collect(),
    )
}

/// Per-sequence bytes that do not grow with the context: every KDA layer's
/// SSM state and conv window, and the indexer layers' pending pool rows.
pub(super) fn fixed_state_bytes(text: &Value) -> Option<u64> {
    let config = config(text)?;
    let (full, _, linear) = layer_counts(&config);
    let bytes = act_bytes(text);
    let heads = config.linear_num_heads as u64;
    let head_dim = config.linear_head_dim as u64;
    let kernel = config.linear_conv_kernel_dim as u64;
    let ssm = heads
        .saturating_mul(head_dim)
        .saturating_mul(head_dim)
        .saturating_mul(4);
    let conv = kernel
        .saturating_sub(1)
        .saturating_mul(3)
        .saturating_mul(heads)
        .saturating_mul(head_dim)
        .saturating_mul(bytes);
    // Pending keys and gate logits: at most `kpool - 1` rows each.
    let pending = (config.index_kpool as u64)
        .saturating_sub(1)
        .saturating_mul(2)
        .saturating_mul(config.index_head_dim as u64)
        .saturating_mul(bytes);
    Some(
        linear
            .saturating_mul(ssm.saturating_add(conv))
            .saturating_add(full.saturating_mul(pending)),
    )
}
