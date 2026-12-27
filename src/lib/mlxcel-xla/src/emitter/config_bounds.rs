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

use super::config::{Config, MoeScoring};
use super::layer_attn::MAX_LAYER_HEAD_DIM;
use super::moe_families::{MAX_EXPERT_GROUPS, check_counts};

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
            "{who} head size {head_dim} (head_dim) with num_attention_heads {n_q} is out of range \
             (1 to {MAX_LAYER_HEAD_DIM} per head)"
        ));
    }
    Ok(())
}

/// Check that the element count `dims[0] * dims[1] * ..` fits a `usize`.
fn check_product(what: &str, dims: &[usize]) -> Result<(), String> {
    dims.iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .map(|_| ())
        .ok_or_else(|| format!("config.json {what} {dims:?} overflows"))
}

impl Config {
    /// Check the attention, MLA, MoE, MLP and short-conv dimensions the shared
    /// components multiply. Attention-free families have no heads to check;
    /// the SSM and delta mixers validate their own dimensions.
    pub(super) fn validate_dimensions(&self) -> Result<(), String> {
        const WHO: &str = "config.json";
        if self.n_layers == 0 {
            return Err(format!("{WHO} num_hidden_layers must be positive, got 0"));
        }
        if (0..self.n_layers).any(|li| self.layer_mixer(li).has_attention()) {
            check_attention_dims(WHO, self.n_q, self.n_kv, self.head_dim)?;
        }
        // A stored per-layer table checks its own rows below.
        let rotary = self.rotary_width();
        if self.layer_attn_table.is_none()
            && (rotary == 0 || rotary > self.head_dim || !rotary.is_multiple_of(2))
            && (0..self.n_layers)
                .any(|li| self.layer_mixer(li).has_attention() && self.layer_uses_rope(li))
        {
            return Err(format!(
                "{WHO} RoPE rotates {rotary} of {} head dims (head_dim * \
                 partial_rotary_factor); the width must be positive, even and at most the \
                 head size",
                self.head_dim
            ));
        }
        if let Some(mla) = self.mla {
            mla.validate(self.n_q).map_err(|e| format!("{WHO} {e}"))?;
        }
        if let Some(moe) = &self.moe {
            check_counts(WHO, moe.n_experts, moe.top_k, moe.intermediate)?;
            if let MoeScoring::Sigmoid { n_group, .. } = moe.scoring
                && n_group > MAX_EXPERT_GROUPS
            {
                return Err(format!(
                    "{WHO} MoE expert group count (n_group) {n_group} is above the supported \
                     {MAX_EXPERT_GROUPS}"
                ));
            }
            // Twice the width: a checkpoint may store gate and up fused.
            check_product(
                "expert bank experts * 2 * intermediate * hidden_size",
                &[moe.n_experts, 2, moe.intermediate, self.hidden],
            )?;
            if let Some(shared) = moe.shared {
                if shared.intermediate == 0 {
                    return Err(format!("{WHO} shared expert width must be positive, got 0"));
                }
                check_product(
                    "shared expert 2 * intermediate * hidden_size",
                    &[2, shared.intermediate, self.hidden],
                )?;
            }
        }
        check_product(
            "MLP 2 * intermediate_size * hidden_size",
            &[2, self.inter, self.hidden],
        )?;
        check_product(
            "embedding vocab_size * hidden_size",
            &[self.vocab, self.hidden],
        )?;
        if let Some(short_conv) = &self.short_conv {
            short_conv.validate()?;
        }
        self.validate_layer_attn()?;
        self.validate_layer_extras()?;
        self.validate_layer_loop()?;
        self.check_loop_buffers(1)
    }

    /// Recheck the visit-dependent f32 byte counts once the runtime has
    /// selected the actual capacity and number of decode slots.
    pub(crate) fn check_loop_buffers(&self, rows: usize) -> Result<(), String> {
        if self.layer_loop.is_none_or(|l| l.passes == 1) {
            return Ok(());
        }
        check_product(
            "layer loop KV cache bytes",
            &[
                rows,
                self.attn_layer_count(),
                self.context_capacity,
                self.cache_heads(),
                self.cache_dim(),
                size_of::<f32>(),
            ],
        )?;
        for state in self.state_tensors() {
            let mut dims = vec![rows, size_of::<f32>()];
            dims.extend(state.dims);
            check_product(&format!("layer loop {} bytes", state.name), &dims)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "config_bounds_tests.rs"]
mod tests;
