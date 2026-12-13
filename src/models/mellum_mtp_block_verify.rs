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

//! Batched MTP verify forward for Mellum (issue #3878).
//!
//! One forward over the `[bonus] ++ draft` block in place of one decode step
//! per position. See [`crate::models::mtp_block_verify`] for the split: the
//! projections, norms, RoPE, MoE router, routed experts and LM head run over
//! the block where the [`BlockVerifyPlan`] says so, and each layer's cache
//! writes and attention calls stay the single-token decode step's own.
//!
//! ## Cache writes and rollback
//!
//! Every block row is written to the layer cache as its own single-token
//! append, in order, and attends the view that append returns. A rotating
//! (sliding) cache therefore sees exactly the writes classic decode makes:
//! the ring is read in physical slot order once it has wrapped, each
//! overwrite is logged in the decode-write undo log with the row it
//! destroyed, and `mtp_rollback_for_sequence` unwinds a rejected tail the
//! same way it does for the chain, whether or not the block crossed the wrap
//! point. No block-level cache write exists to undo.

use mlxcel_core::cache::{LayerState, flush_decode_undo_rows};
use mlxcel_core::{MlxArray, UniquePtr};

use super::{Attention, DecoderLayer, MLPType, MellumModel, SparseMoeBlock};
use crate::models::mtp_block_verify::{
    BlockVerifyPlan, block_or_rows, block_projection, block_tied_head, by_row_groups, rows_of,
};
use crate::models::switch_layers::fused_moe_enabled;

/// Rows of the block one MoE call may take: `SwitchGLU::forward` moves to its
/// expert-sorted gather at 64 (token, expert) pairs, a different reduction
/// from the unsorted one a decode step takes, so the block stays below it.
fn moe_row_group(top_k: usize) -> i32 {
    (63 / top_k.max(1)).max(1) as i32
}

impl Attention {
    /// The rotary embedding of `x` (`[1, heads, rows, head_dim]`) whose first
    /// row sits at absolute position `offset`, as [`Self::forward`] applies it.
    fn verify_rope(&self, x: &MlxArray, offset: i32) -> UniquePtr<MlxArray> {
        match &self.rope_freqs {
            Some(freqs) => {
                let scaled;
                let x = if (self.rope_mscale - 1.0).abs() > 1e-6 {
                    scaled = mlxcel_core::multiply_scalar(x, self.rope_mscale);
                    &scaled
                } else {
                    x
                };
                mlxcel_core::fast_rope_with_freqs(x, self.head_dim, false, 1.0, offset, freqs)
            }
            None => mlxcel_core::fast_rope(x, self.head_dim, false, self.rope_base, 1.0, offset),
        }
    }

    /// [`Self::forward`] over a verify block `x` (`[1, rows, hidden]`).
    fn forward_verify_block(
        &self,
        x: &MlxArray,
        cache: &mut LayerState,
        plan: BlockVerifyPlan,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, rows) = (shape[0], shape[1]);
        let project = |linear: &mlxcel_core::layers::UnifiedLinear, input: &MlxArray| {
            if plan.projections {
                block_projection(linear, input)
            } else {
                by_row_groups(input, 1, 1, |row, _| linear.forward(row))
            }
        };
        let q = project(&self.q_proj, x);
        let k = project(&self.k_proj, x);
        let v = project(&self.v_proj, x);

        let q = mlxcel_core::reshape(&q, &[b, rows, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, rows, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, rows, self.num_kv_heads, self.head_dim]);
        let q = block_or_rows(plan.norms, &q, 1, |q, _| self.q_norm.forward(q));
        let k = block_or_rows(plan.norms, &k, 1, |k, _| self.k_norm.forward(k));

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset();
        let q = block_or_rows(plan.rope, &q, 2, |q, row| self.verify_rope(q, offset + row));
        let k = block_or_rows(plan.rope, &k, 2, |k, row| self.verify_rope(k, offset + row));

        // One single-token append and one decode-shaped attention per row.
        let mut attended = Vec::with_capacity(rows as usize);
        for row in 0..rows {
            let k_row = rows_of(&k, 2, row, row + 1);
            let v_row = rows_of(&v, 2, row, row + 1);
            let (cache_k, cache_v) = match cache {
                LayerState::Kv(cache) => cache.update_and_fetch(k_row, v_row),
                LayerState::Rotating(cache) => {
                    let view = cache.update_and_fetch(k_row, v_row);
                    // The row this write destroyed is copied out before the
                    // next row's write (the `flush_decode_undo_rows`
                    // contract), as the chain does once per step.
                    flush_decode_undo_rows(std::iter::once(&mut *cache));
                    view
                }
                other => panic!(
                    "Mellum verify over a {} layer: the layer state does not match \
                     layer_state_kinds()",
                    other.storage_name()
                ),
            };
            let q_row = rows_of(&q, 2, row, row + 1);
            attended.push(mlxcel_core::causal_attention(
                &q_row,
                &cache_k,
                &cache_v,
                self.scale,
                0.0,
                self.window_size,
            ));
        }
        let refs: Vec<&MlxArray> = attended
            .iter()
            .map(|row| row.as_ref().expect("attention returns an array"))
            .collect();
        let out = match refs.as_slice() {
            [one] => mlxcel_core::copy(one),
            _ => mlxcel_core::concatenate_many(&refs, 2),
        };
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        let out = mlxcel_core::reshape(&out, &[b, rows, self.num_heads * self.head_dim]);
        project(&self.o_proj, &out)
    }
}

impl SparseMoeBlock {
    /// [`Self::forward`] over a verify block `x` (`[1, rows, hidden]`): the
    /// router's gate projection per `plan.router`, the routing itself and the
    /// experts' gathers over the block.
    fn forward_verify_block(&self, x: &MlxArray, plan: BlockVerifyPlan) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (rows, hidden) = (shape[1], shape[2]);
        let per_row = || by_row_groups(x, 1, 1, |row, _| self.forward(row));
        if !plan.mlp {
            return per_row();
        }
        let x_flat = mlxcel_core::reshape(x, &[rows, hidden]);
        let logits = if plan.router {
            block_projection(&self.gate, &x_flat)
        } else {
            by_row_groups(&x_flat, 0, 1, |x, _| self.gate.forward(x))
        };
        let (topk, scores) = self.route(&logits);
        // A decode step on quantized experts takes the fused expert kernel,
        // which has no multi-row form: such a layer runs whole, per row.
        if fused_moe_enabled()
            && self
                .switch_mlp
                .forward_fused_kernel(
                    &rows_of(&x_flat, 0, 0, 1),
                    &rows_of(&topk, 0, 0, 1),
                    &rows_of(&scores, 0, 0, 1),
                )
                .is_some()
        {
            return per_row();
        }
        let group = moe_row_group(self.num_experts_per_tok);
        let out = by_row_groups(&x_flat, 0, group, |part, start| {
            let end = start + mlxcel_core::array_shape(part)[0];
            self.gather_experts(
                part,
                &rows_of(&topk, 0, start, end),
                &rows_of(&scores, 0, start, end),
            )
        });
        mlxcel_core::reshape(&out, &shape)
    }
}

impl DecoderLayer {
    /// [`Self::forward`] over a verify block.
    fn forward_verify_block(
        &self,
        x: &MlxArray,
        cache: &mut LayerState,
        plan: BlockVerifyPlan,
    ) -> UniquePtr<MlxArray> {
        let normed = block_or_rows(plan.norms, x, 1, |x, _| self.input_layernorm.forward(x));
        let attn_out = self.self_attn.forward_verify_block(&normed, cache, plan);
        let h = mlxcel_core::add(x, &attn_out);

        let normed = block_or_rows(plan.norms, &h, 1, |h, _| {
            self.post_attention_layernorm.forward(h)
        });
        let mlp_out = match &self.mlp {
            MLPType::MoE(moe) => moe.forward_verify_block(&normed, plan),
            // A dense MLP is three projections.
            MLPType::Dense(mlp) => {
                block_or_rows(plan.mlp && plan.projections, &normed, 1, |rows, _| {
                    mlp.forward(rows)
                })
            }
        };
        mlxcel_core::add(&h, &mlp_out)
    }
}

impl MellumModel {
    /// The verify block `tokens` on `caches` under `plan`: `(logits
    /// [1, rows, vocab], post-norm hidden [1, rows, hidden])`, with every
    /// cache left as `tokens.len()` single-token decode steps leave it.
    ///
    /// The caller holds the `DecodeLookaheadAppendScope` and has sized the
    /// rotating caches' undo logs.
    ///
    /// Used by: `MellumWrapper::mtp_verify_with_mode`, the exactness probe.
    pub(crate) fn forward_verify_block(
        &self,
        tokens: &[i32],
        caches: &mut [LayerState],
        plan: BlockVerifyPlan,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let ids = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let mut h = self.embed_tokens.forward(&ids);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward_verify_block(&h, cache, plan);
        }
        let normed = block_or_rows(plan.norms, &h, 1, |h, _| self.norm.forward(h));
        let logits = if plan.head {
            match &self.lm_head {
                Some(head) => block_projection(head, &normed),
                None => block_tied_head(&self.embed_tokens, &normed),
            }
        } else {
            by_row_groups(&normed, 1, 1, |h, _| self.project_normed(h))
        };
        (logits, normed)
    }
}
