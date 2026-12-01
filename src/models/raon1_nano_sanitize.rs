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

//! The Raon-1 nano steps of weight sanitize (#3438), ahead of mini's
//! (`raon1_mini_sanitize.rs`: RDA conv fuse, `kv_b_proj` split, layers past
//! `num_hidden_layers` dropped, quantized-plane checks).
//!
//! - The release stores the four PLE matrices as bare parameters
//!   (`model.per_layer_inputs.table`, `.embedding_projection`,
//!   `model.layers.N.per_layer_input_gate.gate`, `.projection`); they are
//!   renamed `{name}.weight`, the name the MLX export already uses.
//! - With `tie_word_embeddings` the head is `embed_tokens`, as the reference
//!   ties it: `lm_head.*` (the release's `model-tied-lm-head.safetensors`
//!   copy, or the copy the shared loader makes for a tied checkpoint) is
//!   not retained or used as an output head. Sanitize runs after shard loading.
//!
//! Both steps are no-ops on their own output, so the pass stays idempotent.

use super::raon1_mini_config::Raon1MiniConfig;
use mlxcel_core::weights::WeightMap;

const MODEL_PLE: [&str; 2] = [
    "model.per_layer_inputs.table",
    "model.per_layer_inputs.embedding_projection",
];
const LAYER_PLE: [&str; 2] = [
    ".per_layer_input_gate.gate",
    ".per_layer_input_gate.projection",
];

/// Whether `key` is one of the bare PLE parameters (one pass over the keys,
/// whatever `num_hidden_layers` says).
fn is_bare_ple(key: &str) -> bool {
    MODEL_PLE.contains(&key)
        || (key.starts_with("model.layers.") && LAYER_PLE.iter().any(|leaf| key.ends_with(leaf)))
}

pub(super) fn sanitize_nano(weights: &mut WeightMap, config: &Raon1MiniConfig) {
    let bare: Vec<String> = weights.keys().filter(|k| is_bare_ple(k)).cloned().collect();
    for key in bare {
        if let Some(w) = weights.remove(&key) {
            weights.insert(format!("{key}.weight"), w);
        }
    }
    if config.tie_word_embeddings {
        for leaf in ["weight", "scales", "biases"] {
            weights.remove(&format!("lm_head.{leaf}"));
        }
    }
}
