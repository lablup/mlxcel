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

//! Nanbeige4.2 `config.json`: the Llama fields plus the loop controls.
//!
//! Mirrors `ModelArgs` in `mlx_lm/models/nanbeige.py` (ml-explore/mlx-lm#1597):
//! the decoder fields are exactly the Llama ones, so they parse through
//! [`crate::models::llama3::ModelArgs`] (which also lifts `rope_parameters`),
//! and the loop fields parse beside them from the same object.

use serde::{Deserialize, Deserializer};

use crate::models::llama3;

/// Upper bound on `effective_num_loops * num_hidden_layers`, the KV cache
/// count one sequence allocates. The published checkpoint needs 44; the bound
/// only stops a corrupt loop count from allocating millions of caches.
/// `cache_slots` rejects a zero-layer config, so with at least one layer the
/// cap also bounds the loop count (and the per-loop graph the forward pass
/// builds) to `MAX_CACHE_SLOTS`.
pub const MAX_CACHE_SLOTS: usize = 1 << 16;

/// The flags of the reference implementation that have no weights of their
/// own. Loading a checkpoint that turns one on would silently run a different
/// model, so a truthy value is a load error (upstream raises
/// `NotImplementedError` for the same three).
pub const UNSUPPORTED_FLAGS: [&str; 3] = [
    "enable_double_loop_split",
    "loop_share_kv",
    "enable_depth_attention",
];

/// The loop fields, read from the same object as the Llama fields.
///
/// The three unsupported flags are `null` in the published config, not
/// `false`, so they parse as `Option<bool>` and `null`, absent and `false` all
/// mean off. `loop_loss_weights` may be `null` or `[]`; both mean "not set".
#[derive(Debug, Clone, Default, Deserialize)]
struct LoopFields {
    #[serde(default)]
    num_loops: Option<usize>,
    #[serde(default)]
    loop_loss_weights: Option<Vec<f64>>,
    #[serde(default)]
    skip_loop_final_norm: Option<bool>,
    #[serde(default)]
    enable_double_loop_split: Option<bool>,
    #[serde(default)]
    loop_share_kv: Option<bool>,
    #[serde(default)]
    enable_depth_attention: Option<bool>,
}

/// Parsed and validated Nanbeige configuration.
#[derive(Debug, Clone)]
pub struct ModelArgs {
    /// The Llama decoder fields (`hidden_size`, heads, RoPE, quantization...).
    pub base: llama3::ModelArgs,
    /// `num_loops` as declared (default 1).
    pub num_loops: usize,
    /// `loop_loss_weights` as declared; empty when absent, `null` or `[]`.
    pub loop_loss_weights: Vec<f64>,
    /// Apply `model.norm` once after the last loop instead of after every loop.
    pub skip_loop_final_norm: bool,
}

impl ModelArgs {
    /// How many times the layer stack runs.
    ///
    /// `len(loop_loss_weights) + 1` when the checkpoint was trained with
    /// per-loop losses (one weight per extra loop), `num_loops` otherwise.
    /// An empty list counts as unset, so `[]` gives `num_loops`, not 1.
    pub fn effective_num_loops(&self) -> usize {
        if self.loop_loss_weights.is_empty() {
            self.num_loops
        } else {
            self.loop_loss_weights.len().saturating_add(1)
        }
    }

    /// KV caches one sequence needs: one per layer per loop. Loop `i` uses
    /// slots `[i * n_layers, (i + 1) * n_layers)`.
    pub fn cache_slots(&self) -> Result<usize, String> {
        let loops = self.effective_num_loops();
        if loops == 0 {
            return Err(
                "nanbeige config: effective_num_loops is 0 (num_loops must be at least 1)"
                    .to_string(),
            );
        }
        // Zero layers would make the product 0 for any loop count, letting an
        // unbounded loop count through to the forward pass.
        if self.base.num_hidden_layers == 0 {
            return Err(
                "nanbeige config: num_hidden_layers is 0 (a zero-layer model is not runnable)"
                    .to_string(),
            );
        }
        let slots = loops
            .checked_mul(self.base.num_hidden_layers)
            .filter(|slots| *slots <= MAX_CACHE_SLOTS)
            .ok_or_else(|| {
                format!(
                    "nanbeige config: {loops} loops x {} layers exceeds the {MAX_CACHE_SLOTS} KV cache limit",
                    self.base.num_hidden_layers
                )
            })?;
        Ok(slots)
    }

    /// Reject what this implementation cannot run.
    pub fn validate(&self) -> Result<(), String> {
        self.cache_slots().map(|_| ())
    }

    pub fn group_size(&self) -> i32 {
        self.base.group_size()
    }

    pub fn bits(&self) -> i32 {
        self.base.bits()
    }
}

impl<'de> Deserialize<'de> for ModelArgs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;

        let value = serde_json::Value::deserialize(deserializer)?;
        let loops = LoopFields::deserialize(&value).map_err(D::Error::custom)?;
        let flags = [
            loops.enable_double_loop_split,
            loops.loop_share_kv,
            loops.enable_depth_attention,
        ];
        for (name, flag) in UNSUPPORTED_FLAGS.iter().zip(flags) {
            if flag == Some(true) {
                return Err(D::Error::custom(format!(
                    "nanbeige config: {name} is not supported (the reference feature has no weights in the checkpoint, so it would load as a different model)"
                )));
            }
        }
        // The trait impl, not the inherent `remote = "Self"` one, so
        // `rope_parameters` is lifted the way every Llama config is.
        let base =
            <llama3::ModelArgs as Deserialize>::deserialize(value).map_err(D::Error::custom)?;
        let args = Self {
            base,
            num_loops: loops.num_loops.unwrap_or(1),
            loop_loss_weights: loops.loop_loss_weights.unwrap_or_default(),
            skip_loop_final_norm: loops.skip_loop_final_norm.unwrap_or(false),
        };
        args.validate().map_err(D::Error::custom)?;
        Ok(args)
    }
}
