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

//! DeepSeek-V4.1 KV compressor.
//!
//! Only layers listed in `kv_source_layer_ids` own one. Unlike V4's
//! overlapping pooled-KV compressor, V4.1 pools **non-overlapping** groups of
//! `ratio` tokens:
//!
//! ```text
//! latent[g] = kv_norm(sum_{t in group g} kv_proj(x_t) * softmax_{t in g}(gate_proj(x_t)))
//! ```
//!
//! A group is emitted only when it is full; the rows of the group still open
//! are carried to the next call in the cache (`pending_kv` / `pending_gate`),
//! which is what makes chunked prefill produce the same latents as one-shot
//! prefill. The first group of a call sits at absolute group index
//! `first = (start_pos - pending) / ratio`, where `pending` is the number of
//! rows carried into this call; the attention rotates it with
//! `scale = ratio` so it lands on its absolute token position.
//!
//! The compressed latent is RoPE'd and FP4 fake-quantized by the attention
//! layer, and on index-source layers the same latent also feeds the indexer's
//! key projection.

use mlxcel_core::layers::{RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{ModelArgs, get_weight_copy};

/// Pool every complete group in `pending ++ new` and return the open rows.
///
/// `pending_kv` / `pending_gate` are `[B, P, D]` rows carried from earlier
/// calls (or `None`), `kv` / `gate` are this call's `[B, L, D]` rows. The
/// returned `pending_before` is `P`, which the caller uses to place the first
/// emitted group. Pure over the inputs so the carry is unit-testable without
/// model weights.
pub(crate) fn accumulate_groups(
    pending_kv: Option<&MlxArray>,
    pending_gate: Option<&MlxArray>,
    kv: &MlxArray,
    gate: &MlxArray,
    ratio: i32,
) -> (
    Option<UniquePtr<MlxArray>>,
    Option<UniquePtr<MlxArray>>,
    Option<UniquePtr<MlxArray>>,
    i32,
) {
    let empty = mlxcel_core::utils::slice_axis(kv, 1, 0, 0);
    let (all_kv, all_gate, pending_before) = match (pending_kv, pending_gate) {
        (Some(pk), Some(pg)) if mlxcel_core::array_shape(pk)[1] > 0 => {
            let len = mlxcel_core::array_shape(pk)[1];
            (
                mlxcel_core::concatenate(pk, kv, 1),
                mlxcel_core::concatenate(pg, gate, 1),
                len,
            )
        }
        _ => (mlxcel_core::copy(kv), mlxcel_core::copy(gate), 0),
    };

    let shape = mlxcel_core::array_shape(&all_kv);
    let (b, total, d) = (shape[0], shape[1], shape[2]);
    let full = total - total % ratio;
    let latent = if full == 0 {
        None
    } else {
        let kv_full = mlxcel_core::utils::slice_axis(&all_kv, 1, 0, full);
        let gate_full = mlxcel_core::utils::slice_axis(&all_gate, 1, 0, full);
        let groups = full / ratio;
        let kv_groups = mlxcel_core::reshape(&kv_full, &[b, groups, ratio, d]);
        let gate_groups = mlxcel_core::reshape(&gate_full, &[b, groups, ratio, d]);
        let weights = mlxcel_core::softmax_precise(&gate_groups, 2);
        let pooled = mlxcel_core::sum_axis(&mlxcel_core::multiply(&kv_groups, &weights), 2, false);
        Some(pooled)
    };
    let new_pending_kv = if full < total {
        Some(mlxcel_core::utils::slice_axis(&all_kv, 1, full, total))
    } else {
        Some(empty)
    };
    let new_pending_gate = if full < total {
        Some(mlxcel_core::utils::slice_axis(&all_gate, 1, full, total))
    } else {
        let empty_gate = mlxcel_core::utils::slice_axis(gate, 1, 0, 0);
        Some(empty_gate)
    };
    (latent, new_pending_kv, new_pending_gate, pending_before)
}

pub(crate) struct Compressor {
    pub(crate) ratio: i32,
    kv_proj: UnifiedLinear,
    gate_proj: Option<UnifiedLinear>,
    kv_norm: RMSNorm,
}

impl Compressor {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        ratio: i32,
    ) -> Result<Self, String> {
        let gate_proj = if ratio > 1 {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                args.group_size(),
                args.bits(),
            )?)
        } else {
            None
        };
        Ok(Self {
            ratio,
            kv_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.kv_proj"),
                args.group_size(),
                args.bits(),
            )?,
            gate_proj,
            kv_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.kv_norm.weight"))?,
                args.rms_norm_eps,
            ),
        })
    }

    /// Pool this call's tokens into complete group latents.
    ///
    /// Returns `(latent [B, G, head_dim] or None, first group index, new
    /// pending kv, new pending gate)`. The caller stores the pending rows back
    /// in the layer cache.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        start_pos: i32,
        pending_kv: Option<&MlxArray>,
        pending_gate: Option<&MlxArray>,
    ) -> (
        Option<UniquePtr<MlxArray>>,
        i32,
        Option<UniquePtr<MlxArray>>,
        Option<UniquePtr<MlxArray>>,
    ) {
        if self.ratio == 1 {
            let latent = self.kv_norm.forward(&self.kv_proj.forward(x));
            return (Some(latent), start_pos, None, None);
        }
        let h = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let kv = self.kv_proj.forward(&h);
        let gate = self
            .gate_proj
            .as_ref()
            .expect("ratio > 1 has a gate projection")
            .forward(&h);
        let (latent, pending_kv, pending_gate, pending_before) =
            accumulate_groups(pending_kv, pending_gate, &kv, &gate, self.ratio);
        // A group takes the position of its first token. The RoPE scale
        // multiplies the offset by the ratio, so the caller rotates with the
        // absolute group index.
        let first = (start_pos.saturating_sub(pending_before)) / self.ratio;
        let latent = latent.map(|l| {
            let l = mlxcel_core::astype(&l, mlxcel_core::array_dtype(x));
            self.kv_norm.forward(&l)
        });
        (latent, first, pending_kv, pending_gate)
    }
}

#[cfg(test)]
#[path = "deepseek_v41_compress_tests.rs"]
mod deepseek_v41_compress_tests;
