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

//! Batched MTP verify forward for Nemotron-H (issue #3878).
//!
//! One forward over the `[bonus] ++ draft` block in place of one decode step
//! per position. See [`crate::models::mtp_block_verify`] for the split and
//! for which sub-operations a [`BlockVerifyPlan`] batches. Per block type,
//! with every plan flag on:
//!
//! A projection "over the block" is
//! [`crate::models::mtp_block_verify::block_projection`]: a dense one reads
//! its weight once and keeps the decode step's bytes per row (issue #3912).
//!
//! - **Attention**: q/k/v/o projections over the block; each row is appended
//!   to the KV cache on its own and attends the view that append returns,
//!   with the decode step's maskless call.
//! - **MLP / MoE**: over the block. The routed experts are gathered in groups
//!   that stay below `SwitchMLP`'s 64-pair sort threshold; the router's dense
//!   gate product has its own plan flag. A layer whose decode step takes the
//!   fused MoE kernel (affine planes, no latent projection) runs whole, one
//!   row at a time.
//! - **Mamba-2**: `in_proj`, the gated norm and `out_proj` over the block;
//!   the causal convolution and the SSM step one position at a time, because
//!   the single-step kernel and the chunked SSD scan differ in bits. The
//!   state after every position is recorded for the rollback, exactly as the
//!   chain records it. A mixer whose decode step may take the fused C++
//!   forward (affine planes) cannot be split and runs whole, one row at a
//!   time.

use mlxcel_core::layers::{KVCache, UnifiedLinear};
use mlxcel_core::utils::slice_axis;
use mlxcel_core::{MlxArray, UniquePtr};

use super::mtp_hooks::{NemotronSpeculativeCapture, NemotronVerifyOutput, clone_mamba_state};
use super::{
    NemotronHAttention, NemotronHBlock, NemotronHMamba2Mixer, NemotronHMixer, NemotronHMoE,
    NemotronHModel, NemotronLayerCache, NemotronMambaCache,
};
use crate::models::mtp_block_verify::{
    BlockVerifyPlan, block_dense, block_or_rows, block_projection, by_row_groups, rows_of,
};

/// Tokens one routed-expert gather may take (see the module docs).
fn moe_row_group(top_k: usize) -> i32 {
    (63 / top_k.max(1)).max(1) as i32
}

fn project(linear: &UnifiedLinear, input: &MlxArray, plan: BlockVerifyPlan) -> UniquePtr<MlxArray> {
    if plan.projections {
        block_projection(linear, input)
    } else {
        by_row_groups(input, 1, 1, |row, _| linear.forward(row))
    }
}

fn concat_rows(rows: &[UniquePtr<MlxArray>], axis: i32) -> UniquePtr<MlxArray> {
    let refs: Vec<&MlxArray> = rows
        .iter()
        .map(|row| row.as_ref().expect("a forward returns an array"))
        .collect();
    match refs.as_slice() {
        [one] => mlxcel_core::copy(one),
        _ => mlxcel_core::concatenate_many(&refs, axis),
    }
}

impl NemotronHAttention {
    /// [`Self::forward`] over a verify block `x` (`[1, rows, hidden]`).
    fn forward_verify_block(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        plan: BlockVerifyPlan,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (batch, rows) = (shape[0], shape[1]);
        let heads = |array: &MlxArray, count: usize| {
            let split =
                mlxcel_core::reshape(array, &[batch, rows, count as i32, self.head_dim as i32]);
            mlxcel_core::transpose_axes(&split, &[0, 2, 1, 3])
        };
        let queries = heads(&project(&self.q_proj, x, plan), self.n_heads);
        let keys = heads(&project(&self.k_proj, x, plan), self.n_kv_heads);
        let values = heads(&project(&self.v_proj, x, plan), self.n_kv_heads);

        let mut attended = Vec::with_capacity(rows as usize);
        for row in 0..rows {
            let (cache_k, cache_v) = cache.update_and_fetch(
                rows_of(&keys, 2, row, row + 1),
                rows_of(&values, 2, row, row + 1),
            );
            let query = rows_of(&queries, 2, row, row + 1);
            // The decode step's call: one query, no mask.
            // SAFETY: a null mask pointer is the documented "no mask" value.
            attended.push(unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &query,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            });
        }
        let output = concat_rows(&attended, 2);
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, rows, -1]);
        project(&self.o_proj, &output, plan)
    }
}

impl NemotronHMamba2Mixer {
    /// [`Self::forward`] over a verify block `x` (`[1, rows, hidden]`),
    /// pushing the state after every row onto `history`.
    fn forward_verify_block(
        &self,
        x: &MlxArray,
        cache: &mut NemotronMambaCache,
        history: &mut Vec<NemotronMambaCache>,
        plan: BlockVerifyPlan,
    ) -> UniquePtr<MlxArray> {
        let rows = mlxcel_core::array_shape(x)[1];
        if self.decode_step_may_fuse() {
            let outputs: Vec<UniquePtr<MlxArray>> = (0..rows)
                .map(|row| {
                    let out = self.forward(&rows_of(x, 1, row, row + 1), Some(&mut *cache));
                    history.push(clone_mamba_state(cache));
                    out
                })
                .collect();
            return concat_rows(&outputs, 1);
        }
        let projected = project(&self.in_proj, x, plan);
        let mut ys = Vec::with_capacity(rows as usize);
        for row in 0..rows {
            let (y, _gate) =
                self.conv_ssm(&rows_of(&projected, 1, row, row + 1), Some(&mut *cache));
            history.push(clone_mamba_state(cache));
            ys.push(y);
        }
        let y = concat_rows(&ys, 1);
        let gate = slice_axis(&projected, -1, 0, self.intermediate_size as i32);
        let normed = if plan.norms {
            self.norm.forward(&y, Some(&gate))
        } else {
            by_row_groups(&y, 1, 1, |y_row, row| {
                self.norm
                    .forward(y_row, Some(&rows_of(&gate, 1, row, row + 1)))
            })
        };
        self.settle_output(project(&self.out_proj, &normed, plan))
    }
}

impl NemotronHMoE {
    /// [`Self::forward`] over a verify block `x` (`[1, rows, hidden]`): the
    /// router per `plan.router`, the latent projections and the shared expert
    /// per `plan.projections`, the routed experts' gathers over the block.
    fn forward_verify_block(&self, x: &MlxArray, plan: BlockVerifyPlan) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (rows, hidden) = (shape[1], shape[2]);
        // The fused MoE kernel is one call per decode step with no split.
        if !plan.mlp || self.takes_fused_kernel() {
            return by_row_groups(x, 1, 1, |row, _| self.forward(row));
        }
        let x_flat = mlxcel_core::reshape(x, &[rows, hidden]);
        let (indices, scores) = if plan.router {
            self.gate.select(&block_dense(&x_flat, &self.gate.weight))
        } else {
            let routed: Vec<_> = (0..rows)
                .map(|row| self.gate.forward(&rows_of(&x_flat, 0, row, row + 1)))
                .collect();
            let (indices, scores): (Vec<_>, Vec<_>) = routed.into_iter().unzip();
            (concat_rows(&indices, 0), concat_rows(&scores, 0))
        };
        let dense = |linear: &UnifiedLinear, input: &MlxArray| {
            if plan.projections {
                block_projection(linear, input)
            } else {
                by_row_groups(input, 0, 1, |row, _| linear.forward(row))
            }
        };
        let projected;
        let expert_input: &MlxArray = match &self.fc1_latent_proj {
            Some(fc1) => {
                projected = dense(fc1, &x_flat);
                &projected
            }
            None => &x_flat,
        };
        let y = by_row_groups(
            expert_input,
            0,
            moe_row_group(self.gate.top_k),
            |part, start| {
                let end = start + mlxcel_core::array_shape(part)[0];
                self.switch_mlp
                    .forward(part, &rows_of(&indices, 0, start, end))
            },
        );
        let mut result = self.combine_experts(&y, &scores, mlxcel_core::array_dtype(&x_flat));
        if let Some(fc2) = &self.fc2_latent_proj {
            result = dense(fc2, &result);
        }
        if let Some(shared) = &self.shared_experts {
            let shared_out = block_or_rows(plan.projections, &x_flat, 0, |x, _| shared.forward(x));
            result = mlxcel_core::add(&result, &shared_out);
        }
        mlxcel_core::reshape(&result, &shape)
    }
}

impl NemotronHBlock {
    /// [`Self::forward`] over a verify block. A Mamba block takes its cache
    /// and the state history it appends to, an attention block its KV cache.
    fn forward_verify_block(
        &self,
        x: &MlxArray,
        plan: BlockVerifyPlan,
        mamba: Option<(&mut NemotronMambaCache, &mut Vec<NemotronMambaCache>)>,
        kv: Option<&mut KVCache>,
    ) -> UniquePtr<MlxArray> {
        let h = block_or_rows(plan.norms, x, 1, |x, _| self.norm.forward(x));
        let out = match (&self.mixer, mamba, kv) {
            (NemotronHMixer::Mamba(mixer), Some((cache, history)), _) => {
                mixer.forward_verify_block(&h, cache, history, plan)
            }
            (NemotronHMixer::Attention(attention), _, Some(kv)) => {
                attention.forward_verify_block(&h, kv, plan)
            }
            // A dense MLP is two projections.
            (NemotronHMixer::MLP(mlp), _, _) => {
                block_or_rows(plan.mlp && plan.projections, &h, 1, |h, _| mlp.forward(h))
            }
            (NemotronHMixer::MoE(moe), _, _) => moe.forward_verify_block(&h, plan),
            (NemotronHMixer::Mamba(_) | NemotronHMixer::Attention(_), _, _) => {
                panic!("Nemotron-H verify: a stateful block was handed no cache of its kind")
            }
        };
        mlxcel_core::add(x, &out)
    }
}

impl NemotronHModel {
    /// The verify block `tokens` on `caches` under `plan`, with every cache
    /// left as `tokens.len()` single-token decode steps leave it and the
    /// Mamba state after every position captured for the rollback.
    ///
    /// Used by: `NemotronHModel::forward_speculative` (`nemotron_h_mtp_hooks`).
    pub(super) fn forward_speculative_block(
        &self,
        tokens: &[i32],
        caches: &mut [NemotronLayerCache],
        plan: BlockVerifyPlan,
    ) -> NemotronVerifyOutput {
        let ids = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let mut h = self.embeddings.forward(&ids);
        let mut mamba: Vec<Vec<NemotronMambaCache>> = Vec::new();
        let mut slot = 0;
        for (layer, block_type) in self.layers.iter().zip(&self.block_types) {
            if !block_type.needs_cache() {
                h = layer.forward_verify_block(&h, plan, None, None);
                continue;
            }
            h = match &mut caches[slot] {
                NemotronLayerCache::Mamba(cache) => {
                    let mut history = Vec::with_capacity(tokens.len() + 1);
                    history.push(clone_mamba_state(cache));
                    let out =
                        layer.forward_verify_block(&h, plan, Some((cache, &mut history)), None);
                    mamba.push(history);
                    out
                }
                NemotronLayerCache::Attention(kv) => {
                    layer.forward_verify_block(&h, plan, None, Some(kv))
                }
            };
            slot += 1;
        }
        let hidden = block_or_rows(plan.norms, &h, 1, |h, _| self.norm_f.forward(h));
        let logits = if plan.head {
            block_projection(&self.lm_head, &hidden)
        } else {
            by_row_groups(&hidden, 1, 1, |h, _| self.lm_head.forward(h))
        };
        mlxcel_core::eval(&logits);
        NemotronVerifyOutput {
            logits,
            hidden,
            capture: NemotronSpeculativeCapture {
                block_len: tokens.len(),
                mamba,
            },
        }
    }
}
