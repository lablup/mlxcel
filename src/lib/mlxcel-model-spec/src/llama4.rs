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

//! Llama 4 text-decoder facts shared by the MLX model and the OpenXLA
//! emitter (issue #4201).
//!
//! Llama 4 differs from a Llama decoder in its layer schedules and in a
//! position-dependent query scale, and both backends read those facts here:
//!
//! - **NoPE layers.** `no_rope_layers[i]` is 1 when layer `i` rotates with
//!   RoPE and 0 when it skips it; without the list every
//!   `no_rope_layer_interval`-th layer is NoPE ([`interval_uses_rope`]),
//!   every fourth one by default ([`default_uses_rope`]).
//! - **Query/key norm.** With `use_qk_norm`, a RoPE layer divides each query
//!   and key head by its root mean square, with the config's `rms_norm_eps`
//!   inside the root. A NoPE layer has no such norm.
//! - **Chunked attention.** A RoPE layer attends only within its
//!   `attention_chunk_size` block of positions; a NoPE layer attends to the
//!   whole causal context. `layer_types` overrides that per layer
//!   ([`chunked_layers`]).
//! - **Attention temperature tuning.** A NoPE layer scales its queries by
//!   [`temperature_scale`] of the absolute position. Ministral 3 scales every
//!   layer by the same curve without the `+ 1` on the position; both are
//!   [`query_scale`].
//! - **MoE schedule.** `moe_layers` lists the MoE layers; without it every
//!   `interleave_moe_layer_step`-th layer is one ([`interleaved_moe_layer`]).
//!
//! The values follow Hugging Face `Llama4TextConfig` and
//! `Llama4TextAttention`. Meta's own `llama_models/llama4/model.py` agrees: its
//! `nope_layer_interval` is a config field, and its q/k `rmsnorm` takes
//! `args.norm_eps` (1e-5). mlx-lm `llama4.py` hard-codes every fourth layer and
//! an eps of 1e-6 instead (issue #4245).

/// The default `attention_chunk_size` (Hugging Face `Llama4TextConfig`).
pub const DEFAULT_ATTENTION_CHUNK_SIZE: usize = 8192;

/// The default temperature-tuning `floor_scale`.
pub const DEFAULT_FLOOR_SCALE: usize = 8192;

/// The default temperature-tuning `attn_scale`.
pub const DEFAULT_ATTN_SCALE: f32 = 0.1;

/// The default dense-layer MLP width (`intermediate_size_mlp`).
pub const DEFAULT_INTERMEDIATE_SIZE_MLP: usize = 16384;

/// The default `no_rope_layer_interval`: every
/// `NO_ROPE_LAYER_INTERVAL`-th layer is NoPE when the config has no
/// `no_rope_layers` list.
pub const NO_ROPE_LAYER_INTERVAL: usize = 4;

/// The FFN prefix under a decoder layer, MoE or dense.
pub const FEED_FORWARD: &str = "feed_forward";

/// The router stem under [`FEED_FORWARD`] (`router.weight`).
pub const ROUTER: &str = "router";

/// The stacked expert bank stem under [`FEED_FORWARD`] (MLX conversions
/// split Hugging Face's fused `gate_up_proj` into `gate_proj` / `up_proj`).
pub const EXPERTS: &str = "experts";

/// The always-on shared expert stem under [`FEED_FORWARD`].
pub const SHARED_EXPERT: &str = "shared_expert";

/// Whether layer `li` rotates with RoPE under `no_rope_layer_interval`:
/// every layer but each `interval`-th one (Hugging Face
/// `(li + 1) % interval != 0`). Callers pass a positive interval.
#[must_use]
pub fn interval_uses_rope(li: usize, interval: usize) -> bool {
    !(li + 1).is_multiple_of(interval)
}

/// [`interval_uses_rope`] at the default [`NO_ROPE_LAYER_INTERVAL`].
#[must_use]
pub fn default_uses_rope(li: usize) -> bool {
    interval_uses_rope(li, NO_ROPE_LAYER_INTERVAL)
}

/// Whether each layer rotates with RoPE: the declared `no_rope_layers` flags
/// (1 rotates, 0 skips) when present and non-empty, else
/// [`interval_uses_rope`] at the declared `no_rope_layer_interval`
/// ([`NO_ROPE_LAYER_INTERVAL`] when undeclared). Hugging Face treats an empty
/// list like a missing one.
///
/// # Errors
/// When `interval` is zero, or the declared list does not have `n_layers`
/// entries or holds a value other than 0 or 1.
pub fn uses_rope_layers(
    declared: Option<&[u64]>,
    interval: Option<usize>,
    n_layers: usize,
) -> Result<Vec<bool>, String> {
    let interval = interval.unwrap_or(NO_ROPE_LAYER_INTERVAL);
    if interval == 0 {
        return Err("Llama 4 no_rope_layer_interval must be a positive integer".to_string());
    }
    match declared.filter(|list| !list.is_empty()) {
        None => Ok((0..n_layers)
            .map(|li| interval_uses_rope(li, interval))
            .collect()),
        Some(list) if list.len() != n_layers => Err(format!(
            "Llama 4 no_rope_layers has {} entries for {n_layers} layers",
            list.len()
        )),
        Some(list) => list
            .iter()
            .enumerate()
            .map(|(i, &flag)| match flag {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(format!(
                    "Llama 4 no_rope_layers[{i}] = {other} must be 0 (NoPE) or 1 (RoPE)"
                )),
            })
            .collect(),
    }
}

/// Whether each layer attends within its chunk only: the declared
/// `layer_types` when present, else the RoPE layers (`uses_rope`, from
/// [`uses_rope_layers`]).
///
/// # Errors
/// When the declared list does not have one entry per layer, or names a kind
/// other than `chunked_attention` and `full_attention`.
pub fn chunked_layers(
    layer_types: Option<&[&str]>,
    uses_rope: &[bool],
) -> Result<Vec<bool>, String> {
    let Some(types) = layer_types else {
        return Ok(uses_rope.to_vec());
    };
    if let Some(kind) = types
        .iter()
        .find(|kind| !matches!(**kind, "chunked_attention" | "full_attention"))
    {
        return Err(format!(
            "Llama 4 layer_types entry {kind:?} is not supported; the layers are \
             chunked_attention or full_attention"
        ));
    }
    if types.len() != uses_rope.len() {
        return Err(format!(
            "Llama 4 layer_types has {} entries for {} layers",
            types.len(),
            uses_rope.len()
        ));
    }
    Ok(types
        .iter()
        .map(|kind| *kind == "chunked_attention")
        .collect())
}

/// Whether layer `li` is a MoE layer under `interleave_moe_layer_step`:
/// layers `step - 1, 2 * step - 1, ...` (Hugging Face
/// `range(step - 1, n_layers, step)`). A zero step has no MoE layer.
#[must_use]
pub fn interleaved_moe_layer(li: usize, step: usize) -> bool {
    step > 0 && li % step == step - 1
}

/// The per-layer MoE mask: the declared `moe_layers` indices when present,
/// else the [`interleaved_moe_layer`] schedule of `step`.
///
/// # Errors
/// When a declared index is not below `n_layers`.
pub fn moe_layer_mask(
    declared: Option<&[u64]>,
    step: usize,
    n_layers: usize,
) -> Result<Vec<bool>, String> {
    match declared {
        None => Ok((0..n_layers)
            .map(|li| interleaved_moe_layer(li, step))
            .collect()),
        Some(list) => {
            let mut mask = vec![false; n_layers];
            for &li in list {
                let slot = usize::try_from(li)
                    .ok()
                    .and_then(|li| mask.get_mut(li))
                    .ok_or_else(|| format!("Llama 4 moe_layers names layer {li} of {n_layers}"))?;
                *slot = true;
            }
            Ok(mask)
        }
    }
}

/// What Llama 4 adds to the position before it divides by `floor_scale`.
pub const LLAMA4_POSITION_OFFSET: usize = 1;

/// What Ministral 3 adds to the position: nothing (Hugging Face
/// `_get_llama_4_attn_scale` divides the position itself).
pub const MINISTRAL3_POSITION_OFFSET: usize = 0;

/// The position-dependent query scale of Llama 4 and Ministral 3:
/// `ln(1 + floor((pos + position_offset) / floor_scale)) * attn_scale + 1`,
/// in f32 with the position widened before the division.
///
/// It is exactly 1 while `pos + position_offset < floor_scale`. For
/// Ministral 3 `floor_scale` is `original_max_position_embeddings` and
/// `attn_scale` is `llama_4_scaling_beta`.
///
/// Used by: [`temperature_scale`], the MLX `get_llama4_attn_scale` (Ministral
/// 3, Mistral 4 and the models that share it), and the OpenXLA emitter's
/// `temperature_qscale` tests.
#[must_use]
pub fn query_scale(pos: usize, position_offset: usize, floor_scale: usize, attn_scale: f32) -> f32 {
    let steps = ((pos as f32 + position_offset as f32) / floor_scale as f32).floor();
    (1.0 + steps).ln() * attn_scale + 1.0
}

/// The Llama 4 NoPE-layer query scale at absolute position `pos`:
/// [`query_scale`] at [`LLAMA4_POSITION_OFFSET`], as Hugging Face
/// `Llama4TextAttention`.
#[must_use]
pub fn temperature_scale(pos: usize, floor_scale: usize, attn_scale: f32) -> f32 {
    query_scale(pos, LLAMA4_POSITION_OFFSET, floor_scale, attn_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hugging Face values at the edges of the first `floor_scale` block:
    /// 1 at position 0 and 8190, `1 + 0.1 * ln 2` from position 8191 (whose
    /// `pos + 1` reaches 8192) on.
    #[test]
    fn temperature_scale_matches_hugging_face_values() {
        let s = |pos| temperature_scale(pos, DEFAULT_FLOOR_SCALE, DEFAULT_ATTN_SCALE);
        let ln2 = 1.0 + 0.1 * std::f32::consts::LN_2;
        assert_eq!(s(0), 1.0);
        assert_eq!(s(8190), 1.0);
        assert!((s(8191) - ln2).abs() < 1e-7, "{}", s(8191));
        assert!((s(8192) - ln2).abs() < 1e-7, "{}", s(8192));
        let ln3 = 1.0 + 0.1 * 3f32.ln();
        assert!((s(2 * 8192 - 1) - ln3).abs() < 1e-7);
    }

    /// Ministral 3 steps at the threshold itself and Llama 4 one position
    /// before it, so swapping the two offsets fails here.
    #[test]
    fn query_scale_steps_at_each_familys_offset() {
        let n = 16_384;
        let ln = |k: f32| 1.0 + 0.1 * k.ln();
        let ministral = |pos| query_scale(pos, MINISTRAL3_POSITION_OFFSET, n, 0.1);
        assert_eq!(ministral(n - 1), 1.0);
        assert!((ministral(n) - ln(2.0)).abs() < 1e-7);
        assert!((ministral(2 * n - 1) - ln(2.0)).abs() < 1e-7);
        assert!((ministral(2 * n) - ln(3.0)).abs() < 1e-7);
        let llama = |pos| temperature_scale(pos, n, 0.1);
        assert_eq!(llama(n - 2), 1.0);
        assert!((llama(n - 1) - ln(2.0)).abs() < 1e-7);
    }

    #[test]
    fn default_schedule_marks_every_fourth_layer_nope() {
        let flags = uses_rope_layers(None, None, 8).unwrap();
        assert_eq!(flags, [true, true, true, false, true, true, true, false]);
        assert_eq!(uses_rope_layers(Some(&[]), None, 4).unwrap(), flags[..4]);
        assert_eq!(
            uses_rope_layers(Some(&[0, 1]), None, 2).unwrap(),
            [false, true],
            "a declared list wins"
        );
        assert!(uses_rope_layers(Some(&[1]), None, 2).is_err());
        assert!(uses_rope_layers(Some(&[2, 1]), None, 2).is_err());
    }

    /// `no_rope_layer_interval` drives the schedule only without a declared
    /// list, as in Hugging Face `Llama4TextConfig`.
    #[test]
    fn declared_interval_drives_the_undeclared_schedule() {
        assert_eq!(
            uses_rope_layers(None, Some(2), 4).unwrap(),
            [true, false, true, false]
        );
        assert_eq!(
            uses_rope_layers(Some(&[]), Some(1), 2).unwrap(),
            [false, false]
        );
        assert_eq!(
            uses_rope_layers(Some(&[1, 1]), Some(2), 2).unwrap(),
            [true, true]
        );
        assert!(uses_rope_layers(None, Some(0), 4).is_err());
    }

    #[test]
    fn chunked_layers_follow_rope_unless_declared() {
        let rope = [true, false];
        assert_eq!(chunked_layers(None, &rope).unwrap(), rope);
        assert_eq!(
            chunked_layers(Some(&["full_attention", "chunked_attention"]), &rope).unwrap(),
            [false, true]
        );
        assert!(chunked_layers(Some(&["full_attention"]), &rope).is_err());
        assert!(chunked_layers(Some(&["sliding_attention"; 2]), &rope).is_err());
    }

    #[test]
    fn moe_schedule_follows_the_step_or_the_list() {
        assert_eq!(moe_layer_mask(None, 1, 3).unwrap(), [true, true, true]);
        assert_eq!(
            moe_layer_mask(None, 2, 4).unwrap(),
            [false, true, false, true]
        );
        assert_eq!(moe_layer_mask(None, 0, 2).unwrap(), [false, false]);
        assert_eq!(
            moe_layer_mask(Some(&[0, 2]), 1, 3).unwrap(),
            [true, false, true]
        );
        assert!(moe_layer_mask(Some(&[3]), 1, 3).is_err());
    }
}
