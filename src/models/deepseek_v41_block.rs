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

//! DeepSeek-V4.1 decoder block, per-layer cache, and the window/mix helpers.

use std::path::Path;

use mlxcel_core::layers::RMSNorm;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::deepseek_v4::hyper::{HyperConnection, hc_expand};

use super::attention::{SharedState, V41Attention};
use super::engram::EngramHistory;
use super::engram_apply::Engram;
use super::moe::V41Moe;
use super::{ModelArgs, get_weight_copy};

fn scalar_i32(value: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(&[value], &[1])
}

/// Collapse the hyper-connection streams with a supplied `pre` mix.
pub(crate) fn hc_collapse(streams: &MlxArray, pre: &MlxArray) -> UniquePtr<MlxArray> {
    let dtype = mlxcel_core::array_dtype(streams);
    let streams = mlxcel_core::astype(streams, mlxcel_core::dtype::FLOAT32);
    let pre = mlxcel_core::expand_dims(&mlxcel_core::astype(pre, mlxcel_core::dtype::FLOAT32), -1);
    let weighted = mlxcel_core::multiply(&pre, &streams);
    mlxcel_core::astype(&mlxcel_core::sum_axis(&weighted, 2, false), dtype)
}

/// The window rows each query attends to, `-1` for none. The window holds the
/// previous impl rows then this call's.
pub(crate) fn window_indices(previous: i32, length: i32, window: i32) -> UniquePtr<MlxArray> {
    let width = window.min(previous + length);
    let end = mlxcel_core::add(
        &mlxcel_core::arange_i32(0, length, 1),
        &scalar_i32(previous),
    );
    let start = mlxcel_core::maximum(
        &mlxcel_core::add(
            &mlxcel_core::subtract(&end, &scalar_i32(window)),
            &scalar_i32(1),
        ),
        &scalar_i32(0),
    );
    let start = mlxcel_core::reshape(&start, &[length, 1]);
    let cols = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, width, 1), &[1, width]);
    let indices = mlxcel_core::add(
        &mlxcel_core::broadcast_to(&start, &[length, width]),
        &mlxcel_core::broadcast_to(&cols, &[length, width]),
    );
    let end = mlxcel_core::reshape(&end, &[length, 1]);
    let end = mlxcel_core::broadcast_to(&end, &[length, width]);
    let keep = mlxcel_core::less_equal(&indices, &end);
    mlxcel_core::where_cond(&keep, &indices, &scalar_i32(-1))
}

/// Per-layer state: window, closed compressed groups and index keys, and the
/// rows of the open group. Not trimmable (evicted rows cannot be restored).
pub(crate) struct V41LayerCache {
    pub(crate) offset: i32,
    window: Option<UniquePtr<MlxArray>>,
    pub(crate) compress_kv: Option<UniquePtr<MlxArray>>,
    pub(crate) index_k: Option<UniquePtr<MlxArray>>,
    pub(crate) pending_kv: Option<UniquePtr<MlxArray>>,
    pub(crate) pending_gate: Option<UniquePtr<MlxArray>>,
    pub(crate) engram_history: EngramHistory,
    window_size: i32,
}

impl V41LayerCache {
    pub(crate) fn new(window_size: i32) -> Self {
        Self {
            offset: 0,
            window: None,
            compress_kv: None,
            index_k: None,
            pending_kv: None,
            pending_gate: None,
            engram_history: EngramHistory::default(),
            window_size,
        }
    }

    /// Append `kv` (`[B, L, D]`) and return the untrimmed window that the
    /// model's `window_idx` indexes. Storage keeps only the last rows.
    pub(crate) fn update_window(&mut self, kv: &MlxArray) -> UniquePtr<MlxArray> {
        let window = match self.window.take() {
            Some(previous) => mlxcel_core::concatenate(&previous, kv, 1),
            None => mlxcel_core::copy(kv),
        };
        let total = mlxcel_core::array_shape(&window)[1];
        let keep = total.min(self.window_size);
        self.window = Some(mlxcel_core::utils::slice_axis(
            &window,
            1,
            total - keep,
            total,
        ));
        self.offset += mlxcel_core::array_shape(kv)[1];
        window
    }

    pub(crate) fn window_len(&self) -> i32 {
        self.window
            .as_ref()
            .map(|w| mlxcel_core::array_shape(w)[1])
            .unwrap_or(0)
    }

    pub(crate) fn eval_state(&self) {
        for array in [
            &self.window,
            &self.compress_kv,
            &self.index_k,
            &self.pending_kv,
            &self.pending_gate,
        ]
        .into_iter()
        .flatten()
        {
            mlxcel_core::eval(array);
        }
    }
}

pub(crate) struct V41Block {
    attn: V41Attention,
    mlp: V41Moe,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    attn_hc: HyperConnection,
    ffn_hc: HyperConnection,
    pub(crate) engram: Option<Engram>,
}

impl V41Block {
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        layout: Option<&super::engram::EngramLayout>,
        offload_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let engram =
            match layout {
                Some(layout) if layout.layer_ids.contains(&layer_idx) => Some(
                    Engram::from_weights(weights, args, layout, layer_idx, offload_dir)?,
                ),
                _ => None,
            };
        Ok(Self {
            attn: V41Attention::from_weights(
                weights,
                args,
                &format!("{prefix}.self_attn"),
                layer_idx,
            )?,
            mlp: V41Moe::from_weights(weights, args, &format!("{prefix}.mlp"))?,
            input_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{prefix}.input_layernorm.weight"))?,
                args.rms_norm_eps,
            ),
            post_attention_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                )?,
                args.rms_norm_eps,
            ),
            attn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.attn_hc"),
                args.hidden_size as i32,
                args.hc_mult as i32,
                args.hc_sinkhorn_iters as i32,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
            ffn_hc: HyperConnection::from_weights(
                weights,
                &format!("{prefix}.ffn_hc"),
                args.hidden_size as i32,
                args.hc_mult as i32,
                args.hc_sinkhorn_iters as i32,
                args.hc_eps,
                args.rms_norm_eps,
            )?,
            engram,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        streams: &MlxArray,
        pre_mix: &MlxArray,
        start_pos: i32,
        window_idx: &MlxArray,
        cache: &mut V41LayerCache,
        shared: &mut SharedState,
        image_mask: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let (attn_pre, attn_post, attn_comb) = self.attn_hc.coefficients(streams);
        let x = hc_collapse(streams, pre_mix);
        let x = self.input_layernorm.forward(&x);
        let x = self.attn.forward(&x, start_pos, window_idx, cache, shared);
        let streams = hc_expand(&x, streams, &attn_post, &attn_comb);

        let (ffn_pre, ffn_post, ffn_comb) = self.ffn_hc.coefficients(&streams);
        let x = hc_collapse(&streams, &attn_pre);
        let x = self.post_attention_layernorm.forward(&x);
        let x = self.mlp.forward(&x, image_mask);
        let streams = hc_expand(&x, &streams, &ffn_post, &ffn_comb);
        (streams, ffn_pre)
    }
}
