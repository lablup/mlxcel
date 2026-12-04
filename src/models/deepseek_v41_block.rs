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
pub struct V41LayerCache {
    pub(crate) offset: i32,
    window: Option<UniquePtr<MlxArray>>,
    pub(crate) compress_kv: Option<UniquePtr<MlxArray>>,
    pub(crate) index_k: Option<UniquePtr<MlxArray>>,
    pub(crate) pending_kv: Option<UniquePtr<MlxArray>>,
    pub(crate) pending_gate: Option<UniquePtr<MlxArray>>,
    pub(crate) engram_history: EngramHistory,
    window_size: i32,
    /// The open speculation transaction, if any (issue #3262).
    speculation: Option<Speculation>,
}

/// One point-in-time copy of [`V41LayerCache`]. Every array is a deep copy, so
/// a restore is exact even though the cache replaces its handles lazily.
struct V41CacheSnapshot {
    offset: i32,
    window: Option<UniquePtr<MlxArray>>,
    compress_kv: Option<UniquePtr<MlxArray>>,
    index_k: Option<UniquePtr<MlxArray>>,
    pending_kv: Option<UniquePtr<MlxArray>>,
    pending_gate: Option<UniquePtr<MlxArray>>,
    engram: Option<UniquePtr<MlxArray>>,
}

/// A speculation transaction over one cache: the pre-transaction state plus
/// the state after each verified token.
///
/// `steps[i]` is the state after `i + 1` tokens, so `commit(n)` restores
/// `steps[n - 1]` (or `initial` for `n == 0`).
struct Speculation {
    initial: V41CacheSnapshot,
    steps: Vec<V41CacheSnapshot>,
    len: usize,
}

fn snapshot_array(array: &Option<UniquePtr<MlxArray>>) -> Option<UniquePtr<MlxArray>> {
    array.as_ref().map(|array| mlxcel_core::copy(array))
}

#[cfg(test)]
fn arrays_match(a: &Option<UniquePtr<MlxArray>>, b: &Option<UniquePtr<MlxArray>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => mlxcel_core::item_bool(&mlxcel_core::array_equal(a, b, false)),
        _ => false,
    }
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
            speculation: None,
        }
    }

    /// Copy the whole cache state.
    fn snapshot_state(&self) -> V41CacheSnapshot {
        V41CacheSnapshot {
            offset: self.offset,
            window: snapshot_array(&self.window),
            compress_kv: snapshot_array(&self.compress_kv),
            index_k: snapshot_array(&self.index_k),
            pending_kv: snapshot_array(&self.pending_kv),
            pending_gate: snapshot_array(&self.pending_gate),
            engram: self.engram_history.snapshot(),
        }
    }

    fn restore_state(&mut self, snapshot: V41CacheSnapshot) {
        self.offset = snapshot.offset;
        self.window = snapshot.window;
        self.compress_kv = snapshot.compress_kv;
        self.index_k = snapshot.index_k;
        self.pending_kv = snapshot.pending_kv;
        self.pending_gate = snapshot.pending_gate;
        self.engram_history.restore(snapshot.engram);
    }

    /// Open a speculation transaction that will verify `len` tokens.
    ///
    /// Every verified token must then be followed by
    /// [`Self::record_speculation_step`]. Starting a second transaction while
    /// one is open is an error, never a silent reset: the open transaction is
    /// the only way back to the pre-verify state, so discarding it would make
    /// a rollback restore the wrong cache.
    pub(crate) fn start_speculation(&mut self, len: usize) -> Result<(), String> {
        if self.speculation.is_some() {
            return Err(
                "a speculation transaction is already active on this DeepSeek-V4.1 cache; commit \
                 or abort it before starting another"
                    .to_string(),
            );
        }
        self.speculation = Some(Speculation {
            initial: self.snapshot_state(),
            steps: Vec::with_capacity(len),
            len,
        });
        Ok(())
    }

    /// Record the state after one verified token.
    pub(crate) fn record_speculation_step(&mut self) -> Result<(), String> {
        let Some(speculation) = &self.speculation else {
            return Err("no speculation transaction is active on this cache".to_string());
        };
        if speculation.steps.len() >= speculation.len {
            return Err(format!(
                "speculation transaction already recorded {} of {} tokens",
                speculation.steps.len(),
                speculation.len
            ));
        }
        let state = self.snapshot_state();
        self.speculation
            .as_mut()
            .expect("checked above")
            .steps
            .push(state);
        Ok(())
    }

    /// Keep the first `accepted` verified tokens and discard the rest.
    ///
    /// `accepted` must be in `0..=len`; a value outside that range is an
    /// error rather than a clamp, because either end would silently leave the
    /// cache at a state no classic forward ever produced.
    pub(crate) fn commit_speculation(&mut self, accepted: usize) -> Result<(), String> {
        let Some(speculation) = &self.speculation else {
            return Err("no speculation transaction is active on this cache".to_string());
        };
        if accepted > speculation.steps.len() || accepted > speculation.len {
            return Err(format!(
                "speculation commit of {accepted} tokens is outside 0..={} (the transaction \
                 recorded {} tokens)",
                speculation.len,
                speculation.steps.len()
            ));
        }
        let speculation = self
            .speculation
            .take()
            .expect("the transaction was checked above");
        let state = if accepted == 0 {
            speculation.initial
        } else {
            speculation
                .steps
                .into_iter()
                .nth(accepted - 1)
                .expect("index checked")
        };
        self.restore_state(state);
        Ok(())
    }

    /// Restore the pre-transaction state.
    #[allow(dead_code)]
    pub(crate) fn abort_speculation(&mut self) -> Result<(), String> {
        let Some(speculation) = self.speculation.take() else {
            return Err("no speculation transaction is active on this cache".to_string());
        };
        self.restore_state(speculation.initial);
        Ok(())
    }

    /// Commit everything a still-open transaction recorded. The round loop
    /// leaves a transaction open after a full-accept round (it only calls
    /// `rollback_partial` on partial acceptance), so the next verify closes it
    /// here instead of tripping the "already active" guard.
    pub(crate) fn finish_speculation(&mut self) {
        if let Some(accepted) = self
            .speculation
            .as_ref()
            .map(|speculation| speculation.steps.len())
        {
            let _ = self.commit_speculation(accepted);
        }
    }

    /// Whether two caches hold the same state. Test-only: the speculation test
    /// compares a committed cache against a plain forward over the same token
    /// count.
    #[cfg(test)]
    pub(crate) fn state_matches(&self, other: &Self) -> bool {
        self.offset == other.offset
            && arrays_match(&self.window, &other.window)
            && arrays_match(&self.compress_kv, &other.compress_kv)
            && arrays_match(&self.index_k, &other.index_k)
            && arrays_match(&self.pending_kv, &other.pending_kv)
            && arrays_match(&self.pending_gate, &other.pending_gate)
            && arrays_match(
                &self.engram_history.snapshot(),
                &other.engram_history.snapshot(),
            )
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
