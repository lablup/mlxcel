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

//! Layer schedules and block facts of the LFM2 and GraniteMoeHybrid hybrids
//! (issue #4200).
//!
//! Both families interleave a recurrent token mixer with softmax attention and
//! end every block in a dense or MoE feed-forward. The OpenXLA readers read
//! the schedule, the in-projection split and the config defaults from here.
//! The MLX GraniteMoeHybrid model reads its `time_step_limit` default from
//! here; the MLX LFM2 model (`src/models/lfm2.rs`) parses the same schedule
//! and split rules from its typed `ModelArgs`.
//!
//! - LFM2 / LFM2-MoE: a layer is full attention when its index is in
//!   `full_attn_idxs` (the first `lfm2` configs) or its `layer_types` entry is
//!   `"full_attention"` (newer configs and `lfm2_moe`); every other layer is a
//!   gated short convolution. The short conv's `in_proj` emits `[B, C, x]`
//!   along its output axis ([`short_conv_in_proj_rows`]).
//! - GraniteMoeHybrid: `layer_types` names each layer `"mamba"` or
//!   `"attention"`.

use std::ops::Range;

use serde_json::Value;

/// The default `conv_L_cache` of `Lfm2Config` (the short-conv kernel size).
pub const LFM2_DEFAULT_CONV_L_CACHE: usize = 3;

/// The default RoPE base of the first LFM2 release.
pub const LFM2_DEFAULT_ROPE_THETA: f64 = 1_000_000.0;

/// The `time_step_limit` of a GraniteMoeHybrid config that does not set one:
/// `(0, inf)`, so `dt = softplus(dt + dt_bias)` is not clamped.
///
/// The Granite 4.0-H repositories ship no modeling code. transformers'
/// `GraniteMoeHybridConfig` (contributed by IBM) defaults to `(0, inf)`, and so
/// does `dt_limit` of the `mamba_ssm` `Mamba2` module its fast path calls.
/// mlx-lm uses `(0.001, 100.0)`. The checkpoints settle it: they have heads
/// whose `softplus(dt_bias)` is far below `0.001` (down to about `4e-11` in
/// granite-4.0-h-tiny), which a floor in the training forward would have
/// stopped from getting any gradient there. The floor changes those heads'
/// decay and input scale, and the greedy text with them (issues #4200, #4245).
///
/// Used by: `src/models/granitemoehybrid.rs` and the `mlxcel-xla`
/// GraniteMoeHybrid reader.
pub const GRANITE_HYBRID_TIME_STEP_LIMIT: (f32, f32) = (0.0, f32::INFINITY);

/// The rows of the short conv's fused `in_proj` output `[3 * channels]` that
/// hold `B`, `C` and `x`, in that order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShortConvInProjRows {
    /// The input gate `B`, multiplied into `x` before the conv.
    pub b: Range<usize>,
    /// The output gate `C`, multiplied into the conv output.
    pub c: Range<usize>,
    /// The conv input `x`.
    pub x: Range<usize>,
}

/// The `[B, C, x]` split of an LFM2 short conv's `in_proj` for `channels`
/// conv channels (`hidden_size`).
///
/// Used by: the `mlxcel-xla` short-conv mixer
/// (`src/lib/mlxcel-xla/src/emitter/ssm_short_conv.rs`). The MLX model does not
/// call it.
#[must_use]
pub fn short_conv_in_proj_rows(channels: usize) -> ShortConvInProjRows {
    ShortConvInProjRows {
        b: 0..channels,
        c: channels..2 * channels,
        x: 2 * channels..3 * channels,
    }
}

/// Which LFM2 layers are full attention, from `full_attn_idxs` when present,
/// else `layer_types` (`"full_attention"`, every other name a conv layer).
/// Neither key means no attention layer. Mirrors `ModelArgs.__post_init__` of
/// the mlx-lm reference.
///
/// Used by: `lfm2_config` in `mlxcel-xla`
/// (`src/lib/mlxcel-xla/src/emitter/lfm2_config.rs`), the OpenXLA LFM2 and
/// LFM2-MoE config reader. The MLX model does not call it.
pub fn lfm2_attention_layers(config: &Value, n_layers: usize) -> Result<Vec<bool>, String> {
    let mut attention = vec![false; n_layers];
    if let Some(idxs) = config.get("full_attn_idxs").filter(|v| !v.is_null()) {
        let idxs = idxs
            .as_array()
            .ok_or("lfm2 `full_attn_idxs` must be an array of layer indices")?;
        for idx in idxs {
            let li = idx
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or("lfm2 `full_attn_idxs` entries must be non-negative integers")?;
            let slot = attention.get_mut(li).ok_or_else(|| {
                format!("lfm2 `full_attn_idxs` names layer {li}, but there are {n_layers} layers")
            })?;
            *slot = true;
        }
        return Ok(attention);
    }
    if let Some(types) = config.get("layer_types").filter(|v| !v.is_null()) {
        let types = types
            .as_array()
            .ok_or("lfm2 `layer_types` must be an array of strings")?;
        if types.len() != n_layers {
            return Err(format!(
                "lfm2 `layer_types` has {} entries for {n_layers} layers",
                types.len()
            ));
        }
        for (slot, kind) in attention.iter_mut().zip(types) {
            match kind.as_str() {
                Some("full_attention") => *slot = true,
                Some("conv") => {}
                other => {
                    return Err(format!(
                        "lfm2 `layer_types` entry {other:?} is not conv or full_attention"
                    ));
                }
            }
        }
    }
    Ok(attention)
}

/// The dense LFM2 SwiGLU width `Lfm2MLP` builds from the configured
/// `intermediate_size` (`block_ff_dim` in the first configs): with
/// `block_auto_adjust_ff_dim`, `int(2 * ff / 3)`, then the optional
/// `block_ffn_dim_multiplier`, then rounded up to `block_multiple_of`.
pub fn lfm2_ffn_dim(
    ff_dim: usize,
    auto_adjust: bool,
    multiplier: Option<f64>,
    multiple_of: usize,
) -> Result<usize, String> {
    if !auto_adjust {
        return Ok(ff_dim);
    }
    if multiple_of == 0 {
        return Err("lfm2 `block_multiple_of` must be positive".to_string());
    }
    let mut dim = ff_dim.checked_mul(2).ok_or("lfm2 ff dim overflows")? / 3;
    if let Some(m) = multiplier {
        if !(m.is_finite() && m > 0.0) {
            return Err(format!(
                "lfm2 `block_ffn_dim_multiplier` {m} must be positive"
            ));
        }
        dim = (m * dim as f64) as usize;
    }
    dim.div_ceil(multiple_of)
        .checked_mul(multiple_of)
        .ok_or_else(|| "lfm2 ff dim overflows".to_string())
}

/// Which GraniteMoeHybrid layers are Mamba2 mixers (`layer_types[i] ==
/// "mamba"`); `"attention"` is the other kind.
///
/// Used by: the `mlxcel-xla` GraniteMoeHybrid reader (the MLX model reads the
/// same strings through `ModelArgs::is_mamba_layer`).
pub fn granite_hybrid_mamba_layers(config: &Value) -> Result<Vec<bool>, String> {
    config
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or("granitemoehybrid requires `layer_types`")?
        .iter()
        .map(|kind| match kind.as_str() {
            Some("mamba") => Ok(true),
            Some("attention") => Ok(false),
            other => Err(format!(
                "granitemoehybrid `layer_types` entry {other:?} is not mamba or attention"
            )),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm2_schedule_reads_either_key() {
        let old = serde_json::json!({"full_attn_idxs": [1, 3]});
        assert_eq!(
            lfm2_attention_layers(&old, 4).unwrap(),
            [false, true, false, true]
        );
        let new = serde_json::json!({"layer_types": ["conv", "full_attention", "conv"]});
        assert_eq!(
            lfm2_attention_layers(&new, 3).unwrap(),
            [false, true, false]
        );
        assert!(lfm2_attention_layers(&old, 3).is_err());
        assert!(lfm2_attention_layers(&new, 4).is_err());
        let bad = serde_json::json!({"layer_types": ["conv", "mamba"]});
        assert!(lfm2_attention_layers(&bad, 2).is_err());
    }

    #[test]
    fn lfm2_ffn_dim_matches_the_published_checkpoints() {
        // LFM2-350M: block_ff_dim 6656 -> 4437 -> 4608.
        assert_eq!(lfm2_ffn_dim(6656, true, Some(1.0), 256).unwrap(), 4608);
        assert_eq!(lfm2_ffn_dim(7168, false, None, 256).unwrap(), 7168);
        assert!(lfm2_ffn_dim(6656, true, None, 0).is_err());
    }

    #[test]
    fn short_conv_split_is_b_c_x() {
        let rows = short_conv_in_proj_rows(4);
        assert_eq!((rows.b, rows.c, rows.x), (0..4, 4..8, 8..12));
    }

    #[test]
    fn granite_schedule() {
        let cfg = serde_json::json!({"layer_types": ["mamba", "attention"]});
        assert_eq!(granite_hybrid_mamba_layers(&cfg).unwrap(), [true, false]);
        assert!(granite_hybrid_mamba_layers(&serde_json::json!({})).is_err());
    }
}
