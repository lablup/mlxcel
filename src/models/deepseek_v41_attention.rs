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

//! DeepSeek-V4.1 attention: a 128-row sliding window plus the compressed
//! rows the indexer selects.
//!
//! One shared 512-wide KV head serves all 64 query heads. Each layer
//! projects `q = q_b(q_a_norm(q_a(x)))` and `kv = kv_norm(kv_proj(x))`,
//! rotates the **trailing** `qk_rope_head_dim` lanes, FP8 fake-quantizes the
//! KV (block 32) into the window, and attends over
//!
//! * the window rows `window_idx` picks (always the query's causal window),
//! * plus the compressed rows the indexer's top-k picks, when this layer has
//!   a compression ratio and compressed rows exist.
//!
//! The attention softmax runs in float32 with per-head learned sinks. The
//! output is inversely rotated before the block-diagonal `o_a_proj`
//! (`o_groups`-way SwitchLinear) and `o_b_proj`.
//!
//! Window-only layers (`ratio == 0`) use `rope_theta` with no YaRN.
//! Compressing layers use `compress_rope_theta` with the config's
//! `rope_scaling`. Compressed rows are FP4 e2m1 fake-quantized (block 16,
//! e4m3 scale); index queries and keys use FP4 e2m1 (block 32, ue8m0).

use mlxcel_core::layers::{RMSNorm, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::switch_layers::{SwitchLinear, prepare_gather_indices};

use super::compress::Compressor;
use super::fakequant::{fake_quant_fp4_e4m3, fake_quant_fp4_ue8m0, fake_quant_fp8_ue8m0};
use super::indexer::Indexer;
use super::rope::V41Rope;
use super::{ModelArgs, V41LayerCache, get_weight_copy};

/// The shared state earlier layers write and later layers read.
#[derive(Default)]
pub(crate) struct SharedState {
    pub(crate) compress_kv: Option<UniquePtr<MlxArray>>,
    pub(crate) index_k: Option<UniquePtr<MlxArray>>,
    pub(crate) candidates: Option<UniquePtr<MlxArray>>,
    pub(crate) topk_idx: Option<UniquePtr<MlxArray>>,
}

pub(crate) fn append(cached: Option<UniquePtr<MlxArray>>, new: &MlxArray) -> UniquePtr<MlxArray> {
    match cached {
        Some(cached) => mlxcel_core::concatenate(&cached, new, 1),
        None => mlxcel_core::copy(new),
    }
}

pub(crate) struct V41Attention {
    num_heads: i32,
    head_dim: i32,
    o_groups: i32,
    o_lora_rank: i32,
    pub(crate) ratio: i32,
    is_kv_source: bool,
    is_index_source: bool,
    scale: f32,
    q_a_proj: UnifiedLinear,
    q_a_norm: RMSNorm,
    q_b_proj: UnifiedLinear,
    kv_proj: UnifiedLinear,
    kv_norm: RMSNorm,
    o_a_proj: SwitchLinear,
    o_b_proj: UnifiedLinear,
    sinks: UniquePtr<MlxArray>,
    rope: V41Rope,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
}

fn scalar_f32(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, mlxcel_core::dtype::FLOAT32)
}

impl V41Attention {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let ratio = args.compress_ratios[layer_idx] as i32;
        let is_kv_source = args.kv_source_layer_ids.contains(&layer_idx);
        let is_index_source = args.index_source_layer_ids.contains(&layer_idx);
        let rope = if ratio > 0 {
            V41Rope::new(
                args.qk_rope_head_dim,
                args.compress_rope_theta,
                args.rope_scaling.as_ref(),
            )?
        } else {
            V41Rope::new(args.qk_rope_head_dim, args.rope_theta, None)?
        };
        let compressor = if is_kv_source {
            Some(Compressor::from_weights(
                weights,
                args,
                &format!("{prefix}.compressor"),
                ratio,
            )?)
        } else {
            None
        };
        let indexer = if is_index_source {
            Some(Indexer::from_weights(
                weights,
                args,
                &format!("{prefix}.indexer"),
                layer_idx,
                ratio,
            )?)
        } else {
            None
        };
        let sinks = get_weight_copy(weights, &format!("{prefix}.sinks"))?;
        let sink_shape = mlxcel_core::array_shape(&sinks);
        if sink_shape != [args.num_attention_heads as i32] {
            return Err(format!(
                "{prefix}.sinks: expected [{}], got {sink_shape:?}",
                args.num_attention_heads
            ));
        }
        Ok(Self {
            num_heads: args.num_attention_heads as i32,
            head_dim: args.head_dim as i32,
            o_groups: args.o_groups as i32,
            o_lora_rank: args.o_lora_rank as i32,
            ratio,
            is_kv_source,
            is_index_source,
            scale: (args.head_dim as f32).powf(-0.5),
            q_a_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_a_proj"),
                args.group_size(),
                args.bits(),
            )?,
            q_a_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.q_a_norm.weight"))?,
                args.rms_norm_eps,
            ),
            q_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_b_proj"),
                args.group_size(),
                args.bits(),
            )?,
            kv_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.kv_proj"),
                args.group_size(),
                args.bits(),
            )?,
            kv_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.kv_norm.weight"))?,
                args.rms_norm_eps,
            ),
            o_a_proj: SwitchLinear::from_weights(
                weights,
                &format!("{prefix}.o_a_proj"),
                args.group_size(),
                args.bits(),
            )?,
            o_b_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.o_b_proj"),
                args.group_size(),
                args.bits(),
            )?,
            sinks,
            rope,
            compressor,
            indexer,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        start_pos: i32,
        window_idx: &MlxArray,
        cache: &mut V41LayerCache,
        shared: &mut SharedState,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);

        let q_residual = self.q_a_norm.forward(&self.q_a_proj.forward(x));
        let q = self.q_b_proj.forward(&q_residual);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let q = self.rope.apply(&q, start_pos, 1.0, false);

        let kv = self.kv_norm.forward(&self.kv_proj.forward(x));
        let kv = self.rope.apply(&kv, start_pos, 1.0, false);
        let kv = fake_quant_fp8_ue8m0(&kv, 32).expect("head width is a multiple of 32");
        let window = cache.update_window(&kv);

        let mut kvs: Vec<UniquePtr<MlxArray>> = vec![window];
        let mut indices: Vec<UniquePtr<MlxArray>> = vec![mlxcel_core::copy(window_idx)];

        if self.ratio > 0 {
            if self.is_kv_source {
                self.compress(x, start_pos, cache, shared);
            }
            if self.is_index_source {
                let (topk, candidates) = self.indexer.as_ref().expect("index source").forward(
                    x,
                    &q_residual,
                    shared.index_k.as_deref(),
                    shared.candidates.as_deref(),
                    &self.rope,
                    start_pos,
                );
                shared.topk_idx = Some(topk);
                if candidates.is_some() {
                    shared.candidates = candidates;
                }
            }
            let compressed = shared.compress_kv.as_deref();
            let topk = shared.topk_idx.as_deref();
            if let (Some(compressed), Some(topk)) = (compressed, topk)
                && mlxcel_core::array_shape(topk).last().copied().unwrap_or(0) > 0
            {
                kvs.push(mlxcel_core::copy(compressed));
                indices.push(mlxcel_core::copy(topk));
            }
        }

        let outputs: Vec<&MlxArray> = kvs.iter().map(|kv| &**kv).collect();
        let index_refs: Vec<&MlxArray> = indices.iter().map(|idx| &**idx).collect();
        let out = sparse_attention(&q, &outputs, &index_refs, &self.sinks, self.scale);
        let out = self.rope.apply(&out, start_pos, 1.0, true);

        // Block-diagonal output projection: one group per o_groups slice.
        let heads_per_group = self.num_heads / self.o_groups;
        let grouped = mlxcel_core::reshape(
            &out,
            &[b * l, self.o_groups, 1, heads_per_group * self.head_dim],
        );
        let group_ids = mlxcel_core::broadcast_to(
            &mlxcel_core::reshape(
                &mlxcel_core::arange_i32(0, self.o_groups, 1),
                &[1, self.o_groups],
            ),
            &[b * l, self.o_groups],
        );
        let gather = prepare_gather_indices(&grouped, &group_ids);
        let projected =
            self.o_a_proj
                .forward_indexed(&grouped, gather.lhs.as_deref(), &gather.rhs, false);
        let projected = mlxcel_core::reshape(&projected, &[b, l, self.o_groups * self.o_lora_rank]);
        self.o_b_proj.forward(&projected)
    }

    fn compress(
        &self,
        x: &MlxArray,
        start_pos: i32,
        cache: &mut V41LayerCache,
        shared: &mut SharedState,
    ) {
        let compressor = self.compressor.as_ref().expect("kv source layer");
        let (latent, first, pending_kv, pending_gate) = compressor.forward(
            x,
            start_pos,
            cache.pending_kv.as_deref(),
            cache.pending_gate.as_deref(),
        );
        cache.pending_kv = pending_kv;
        cache.pending_gate = pending_gate;
        if let Some(latent) = latent {
            let kv = self.rope.apply(&latent, first, self.ratio as f32, false);
            let kv = fake_quant_fp4_e4m3(&kv, 16).expect("compressed width is a multiple of 16");
            cache.compress_kv = Some(append(cache.compress_kv.take(), &kv));
            if self.is_index_source {
                let indexer = self.indexer.as_ref().expect("index source");
                let key = indexer
                    .project_key(&latent)
                    .expect("kv source indexer owns a key projection");
                let key = self.rope.apply(&key, first, self.ratio as f32, false);
                let key = fake_quant_fp4_ue8m0(&key, 32).expect("index width is a multiple of 32");
                cache.index_k = Some(append(cache.index_k.take(), &key));
            }
        }
        if let Some(kv) = &cache.compress_kv {
            shared.compress_kv = Some(mlxcel_core::copy(kv));
        }
        if let Some(key) = &cache.index_k {
            shared.index_k = Some(mlxcel_core::copy(key));
        }
    }
}

/// Gather each query's rows from one KV array: `[B, K, D]`, indices
/// `[B, L, k]` (-1 picks nothing) -> `[B, L, k, D]`.
fn gather_rows(values: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(indices);
    let (b, l, k) = (shape[0], shape[1], shape[2]);
    let d = mlxcel_core::array_shape(values)[2];
    let safe = mlxcel_core::maximum(indices, &mlxcel_core::from_slice_i32(&[0], &[1]));
    let flat = mlxcel_core::reshape(&safe, &[b, l * k]);
    let expanded = mlxcel_core::expand_dims(&flat, -1);
    let expanded = mlxcel_core::broadcast_to(&expanded, &[b, l * k, d]);
    let gathered = mlxcel_core::take_along_axis(values, &expanded, 1);
    mlxcel_core::reshape(&gathered, &[b, l, k, d])
}

/// Float32 softmax attention over the gathered window and compressed rows,
/// sharing one log-normalizer with the per-head sinks.
fn sparse_attention(
    q: &MlxArray,
    kvs: &[&MlxArray],
    indices: &[&MlxArray],
    sinks: &MlxArray,
    scale: f32,
) -> UniquePtr<MlxArray> {
    let q_shape = mlxcel_core::array_shape(q);
    let (b, l, h, _d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let mut keys: Option<UniquePtr<MlxArray>> = None;
    let mut mask: Option<UniquePtr<MlxArray>> = None;
    for (kv, idx) in kvs.iter().zip(indices.iter()) {
        let gathered = mlxcel_core::astype(&gather_rows(kv, idx), mlxcel_core::dtype::FLOAT32);
        let valid = mlxcel_core::greater_equal(idx, &mlxcel_core::from_slice_i32(&[0], &[1]));
        keys = Some(match keys {
            None => gathered,
            Some(acc) => mlxcel_core::concatenate(&acc, &gathered, 2),
        });
        mask = Some(match mask {
            None => valid,
            Some(acc) => mlxcel_core::concatenate(&acc, &valid, -1),
        });
    }
    let keys = keys.expect("the window always contributes keys");
    let mask = mask.expect("the window always contributes a mask");
    let total = mlxcel_core::array_shape(&keys)[2];

    let q_f = mlxcel_core::astype(q, mlxcel_core::dtype::FLOAT32);
    let keys_t = mlxcel_core::transpose_axes(&keys, &[0, 1, 3, 2]);
    let scores = mlxcel_core::multiply_scalar(&mlxcel_core::matmul(&q_f, &keys_t), scale);
    let mask = mlxcel_core::expand_dims(&mask, 2);
    let mask = mlxcel_core::broadcast_to(&mask, &[b, l, h, total]);
    let neg_inf = scalar_f32(f32::NEG_INFINITY);
    let masked = mlxcel_core::where_cond(&mask, &scores, &neg_inf);

    let normalizer = mlxcel_core::logsumexp_axis(&masked, -1, true);
    let sinks = mlxcel_core::reshape(
        &mlxcel_core::astype(sinks, mlxcel_core::dtype::FLOAT32),
        &[1, 1, h, 1],
    );
    let normalizer = mlxcel_core::logaddexp(&normalizer, &sinks);
    let weights = mlxcel_core::exp(&mlxcel_core::subtract(&masked, &normalizer));
    let out = mlxcel_core::matmul(&weights, &keys);
    mlxcel_core::astype(&out, mlxcel_core::array_dtype(q))
}
