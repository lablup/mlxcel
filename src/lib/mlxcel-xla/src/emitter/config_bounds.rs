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

//! Bounds on the dimensions an untrusted `config.json` declares (issue #4244).
//!
//! The emitter and the loader multiply these dimensions as plain `usize`, and
//! release builds wrap silently, so a config is refused by name here before
//! any graph shape or weight read uses it. [`Config::from_json_str`] runs
//! [`Config::validate_dimensions`] on the result of every family reader. A
//! reader calls the same helpers itself only where it derives a value from the
//! dimensions first, or to name its family in the error.

use super::config::Config;
use super::layer_attn::MAX_LAYER_HEAD_DIM;
use super::moe_families::check_counts;

/// Check that `n_q` query heads group evenly over `n_kv` KV heads. `who`
/// prefixes the error: a family name, `config.json`, or `layer {li}:`.
pub(super) fn check_attention_heads(who: &str, n_q: usize, n_kv: usize) -> Result<(), String> {
    if n_q == 0 || n_kv == 0 || !n_q.is_multiple_of(n_kv) {
        return Err(format!(
            "{who} attention dimensions are invalid: num_attention_heads {n_q} must be a \
             positive multiple of a positive num_key_value_heads {n_kv}"
        ));
    }
    Ok(())
}

/// [`check_attention_heads`], plus a head size within [`MAX_LAYER_HEAD_DIM`]
/// whose attention widths fit a `usize`. The widest is the fused q/k/v
/// projection, at most `3 * n_q * head_dim`.
pub(super) fn check_attention_dims(
    who: &str,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<(), String> {
    check_attention_heads(who, n_q, n_kv)?;
    let fits = n_q
        .checked_mul(head_dim)
        .and_then(|width| width.checked_mul(3))
        .is_some();
    if head_dim == 0 || head_dim > MAX_LAYER_HEAD_DIM || !fits {
        return Err(format!(
            "{who} head size {head_dim} with num_attention_heads {n_q} is out of range \
             (1 to {MAX_LAYER_HEAD_DIM} per head)"
        ));
    }
    Ok(())
}

impl Config {
    /// Check every dimension the shared attention, MLA, MoE and short-conv
    /// components multiply. Attention-free families have no heads to check.
    pub(super) fn validate_dimensions(&self) -> Result<(), String> {
        const WHO: &str = "config.json";
        if (0..self.n_layers).any(|li| self.layer_mixer(li).has_attention()) {
            check_attention_dims(WHO, self.n_q, self.n_kv, self.head_dim)?;
        }
        if let Some(mla) = self.mla {
            mla.validate(self.n_q).map_err(|e| format!("{WHO} {e}"))?;
        }
        if let Some(moe) = &self.moe {
            check_counts(WHO, moe.n_experts, moe.top_k, moe.intermediate)?;
        }
        if let Some(short_conv) = &self.short_conv {
            short_conv.validate()?;
        }
        self.validate_layer_attn()?;
        self.validate_layer_extras()
    }
}

#[cfg(test)]
#[path = "config_bounds_tests.rs"]
mod tests;
