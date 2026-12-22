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

//! Preferred Networks PLaMo 2: interleaved Mamba (SSM) + attention hybrid.
//!
//! PLaMo 2 is a decoder where each layer is EITHER a Mamba mixer OR a GQA
//! attention mixer, chosen by index: `is_mamba(i)` is true when
//! `mamba_enabled && (i % mamba_step) != (mamba_step / 2)` (with a small-model
//! fallback that puts attention only in the last layer). For the `plamo-2-1b`
//! checkpoint (`mamba_step == 2`) this makes the even layers Mamba and the odd
//! layers attention. The either-or layout mirrors LFM2 / Nemotron-H, not the
//! parallel both-per-layer Falcon-H1 block.
//!
//! Mirrored from the mlx-lm reference:
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/plamo2.py
//!
//! ## Three PLaMo 2 specific pieces
//!
//! 1. **Offset RMSNorm and normformer-style double norms.** PLaMo 2's RMSNorm is
//!    `rms_norm(x, weight + offset, eps)`: an additive offset on the learned
//!    weight. The offset is folded into the stored weight at construction time
//!    so the standard mlxcel [`RMSNorm`] (which computes `x_normed * weight`)
//!    reproduces it. Every block applies a POST norm to both the mixer and the
//!    MLP output:
//!
//!    ```text
//!    residual = h; h = pre_mixer_norm(h); h = mixer(h); h = post_mixer_norm(h); h = residual + h
//!    residual = h; h = pre_mlp_norm(h);   h = mlp(h);   h = post_mlp_norm(h);   h = residual + h
//!    ```
//!
//!    The offsets are `pre_mixer = 1.0`, `post_mixer = 1/5`, `pre_mlp = 1.0`,
//!    `post_mlp = 1/(5**1.5)`, and the final `model.norm` offset = `1.0`.
//!
//! 2. **Mamba mixer with a post-conv B/C/dt projection.** Unlike Falcon-H1 /
//!    Mamba2 (where `in_proj` already carries `B`/`C`/`dt`), PLaMo 2 splits
//!    `in_proj` into only `z` (gate) and `x`, runs `x` through the depthwise
//!    causal conv, and then derives `B`, `C`, and `dt` from a SEPARATE
//!    `bcdt_proj(conv_x)`. Each of `B`, `C`, `dt` is RMS-normed (plain norm,
//!    no offset) before `dt` is projected to per-head deltas and the SSD scan
//!    runs. The scan output is gated by `swiglu(z, y) = silu(z) * y`.
//!
//! 3. **Attention with fused qkv and weight=None Q/K norm + per-head scale.**
//!    `qkv_proj` is a single fused projection. After the head reshape, `q` and
//!    `k` are RMS-normed WITHOUT a learned weight (`weight=None`, i.e. a ones
//!    vector) and then multiplied by a per-head learned scale (`q_weight`
//!    `[num_heads, head_dim]`, `k_weight` `[num_kv_heads, head_dim]`). RoPE
//!    (non-traditional) follows with the cache offset. The base is per layer:
//!    `rope_theta` for layers in `full_attention_idx`, `rope_local_theta` for
//!    the rest (both default to 10000, which `plamo-2-1b` uses; PLaMo 2.1 VL
//!    sets both to 1e6).
//!
//! The SSD scan, the conv-state handling, and the fused decode kernel dispatch
//! are adapted from [`super::falcon_h1`] (the shared `mlxcel_core::ssm_update_kernel`
//! path), with two PLaMo 2 differences: the `B`/`C`/`dt` inputs come from the
//! post-conv projection described above, and the SSM time-step limit is the
//! `ssm_update` default `(0.001, 100.0)` (PLaMo 2 passes no explicit limit),
//! not Falcon-H1's open `(0, +inf)`.
//!
//! Because the Mamba conv/SSM state is recurrent (not per-token positional),
//! per-sequence state is stored as scheduler-owned `LayerState` (`Recurrent`
//! for Mamba layers, `Full` for attention layers). Native batched decoding
//! stacks recurrent rows while retaining per-sequence attention offsets.

use super::recurrent_batch::{optional_rows_uniform, split_mamba2, stack_mamba2};
use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::{
    BatchedAttentionMetadata, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use super::mamba2::Mamba2Cache;
#[cfg(test)]
use super::recurrent_snapshot::{push_optional, restore_optional};
use super::ssd_scan::{SSD_CHUNK_SIZE, SSD_SCHEDULE_TOKENS, SsdEval, chunked_ssd_scan};
use super::ssm_layer_state::{LayerStateCodec, LentStates, check_forward_rows, refuse_sequence_id};

// Per-norm offsets (folded into the stored weight at construction time).
// Exposed to `plamo2_tests` so the exact PLaMo 2 offset values stay pinned.
// Used by: PLaMo 2, PLaMo 3 (identical offsets; PLaMo 3 adds q/k norms at 1.0).
pub(crate) const PRE_MIXER_NORM_OFFSET: f32 = 1.0;
pub(crate) const PRE_MLP_NORM_OFFSET: f32 = 1.0;
pub(crate) const FINAL_NORM_OFFSET: f32 = 1.0;

/// `post_mixer_norm` offset: `1.0 / 5`.
pub(crate) fn post_mixer_norm_offset() -> f32 {
    1.0 / 5.0
}

/// `post_mlp_norm` offset: `1.0 / (5 ** 1.5)`.
pub(crate) fn post_mlp_norm_offset() -> f32 {
    1.0 / 5.0_f32.powf(1.5)
}

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,

    #[serde(default = "default_hidden_size_per_head")]
    pub hidden_size_per_head: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    // Mamba mixer dimensions.
    #[serde(default = "default_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_d_conv")]
    pub mamba_d_conv: usize,
    #[serde(default = "default_mamba_num_heads")]
    pub mamba_num_heads: usize,
    #[serde(default = "default_mamba_step")]
    pub mamba_step: usize,
    #[serde(default = "default_true")]
    pub mamba_enabled: bool,

    // `tie_word_embeddings` is absent in the `plamo-2-1b` config; default to
    // true (and the loader falls back to tied when no `lm_head.weight` exists).
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,

    // RoPE bases. `plamo-2-1b` carries none of these keys and keeps base
    // 10000 on every attention layer; the PLaMo 2.1 VL text config sets
    // `rope_theta` and `rope_local_theta` to 1e6 (issue #1380).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_local_theta: Option<f32>,
    #[serde(default)]
    pub full_attention_idx: Option<Vec<usize>>,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

fn default_hidden_size_per_head() -> usize {
    128
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}
fn default_d_state() -> usize {
    64
}
fn default_d_conv() -> usize {
    4
}
fn default_mamba_num_heads() -> usize {
    64
}
fn default_mamba_step() -> usize {
    2
}
fn default_true() -> bool {
    true
}
fn default_rope_theta() -> f32 {
    10000.0
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// Per-head dimension shared by the Mamba head split and the attention head
    /// split (`hidden_size_per_head`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size_per_head
    }

    /// Mamba inner width: `mamba_num_heads * hidden_size_per_head`.
    pub fn mamba_intermediate(&self) -> usize {
        self.mamba_num_heads * self.hidden_size_per_head
    }

    /// Width of the `dt` branch out of `bcdt_proj`: `max(64, hidden_size / 16)`.
    pub fn dt_dim(&self) -> usize {
        std::cmp::max(64, self.hidden_size / 16)
    }

    /// Whether layer `i` is a Mamba layer. Mirrors the reference `is_mamba`:
    /// `mamba_enabled && (i % mamba_step) != (mamba_step / 2)`, with the
    /// small-model fallback (`num_hidden_layers <= mamba_step / 2`) that uses
    /// attention only in the last layer.
    pub fn is_mamba(&self, i: usize) -> bool {
        if !self.mamba_enabled {
            return false;
        }
        if self.num_hidden_layers <= self.mamba_step / 2 {
            return i != self.num_hidden_layers - 1;
        }
        (i % self.mamba_step) != (self.mamba_step / 2)
    }

    /// RoPE base for attention layer `layer_idx`: `rope_theta` when the layer
    /// is listed in `full_attention_idx`, otherwise `rope_local_theta`
    /// (falling back to `rope_theta`), as upstream `Plamo2AttentionMixer`
    /// selects it.
    pub fn rope_base(&self, layer_idx: usize) -> f32 {
        let full = self
            .full_attention_idx
            .as_ref()
            .is_some_and(|idx| idx.contains(&layer_idx));
        if full {
            self.rope_theta
        } else {
            self.rope_local_theta.unwrap_or(self.rope_theta)
        }
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        // `plamo-2-1b` uses `<|plamo:eos|>` (id 2) as EOS.
        super::mamba::parse_eos_token_ids(&self.eos_token_id, 2)
    }
}

// PLaMo 2 Mamba mixer.

struct Plamo2Mamba {
    num_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    ssm_state_size: usize,
    dt_dim: usize,
    conv_kernel_size: usize,
    n_groups: usize,
    rms_norm_eps: f32,
    time_step_limit: (f32, f32),

    in_proj: UnifiedLinear,
    conv_weight: UniquePtr<MlxArray>,
    bcdt_proj: UnifiedLinear,
    dt_proj: UnifiedLinear,
    out_proj: UnifiedLinear,

    dt_norm_weight: UniquePtr<MlxArray>,
    b_norm_weight: UniquePtr<MlxArray>,
    c_norm_weight: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    d_param: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
}

impl Plamo2Mamba {
    /// Depthwise causal conv1d over the `x` branch only (groups ==
    /// `intermediate_size`), with the per-sequence conv-state cache. No bias
    /// (PLaMo 2's `conv1d` has `bias=False`).
    fn conv(&self, conv_input: &MlxArray, cache: Option<&mut Mamba2Cache>) -> UniquePtr<MlxArray> {
        let k = self.conv_kernel_size;
        let shape = mlxcel_core::array_shape(conv_input);
        let batch = shape[0];

        let conv_state_ref = cache
            .as_ref()
            .and_then(|c| c.conv_state.as_ref())
            .and_then(|s| s.as_ref());

        let padded_input = if let Some(conv_st) = conv_state_ref {
            concatenate(conv_st, conv_input, 1)
        } else {
            let conv_dtype = mlxcel_core::array_dtype(conv_input);
            let pad_arr = mlxcel_core::zeros(
                &[batch, (k - 1) as i32, self.intermediate_size as i32],
                conv_dtype,
            );
            concatenate(&pad_arr, conv_input, 1)
        };

        // Persist the trailing `k - 1` time steps as the next conv state.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded_input is not held until the caches are evaluated.
        if let Some(c) = cache {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &padded_input,
                (k - 1) as i32,
            ));
        }

        // Match the conv weight dtype to the (possibly bf16/f16) activations.
        let in_dtype = mlxcel_core::array_dtype(&padded_input);
        let conv_out = if mlxcel_core::array_dtype(&self.conv_weight) == in_dtype {
            mlxcel_core::conv1d(
                &padded_input,
                &self.conv_weight,
                1,
                0,
                1,
                self.intermediate_size as i32,
            )
        } else {
            let w = mlxcel_core::astype(&self.conv_weight, in_dtype);
            mlxcel_core::conv1d(&padded_input, &w, 1, 0, 1, self.intermediate_size as i32)
        };

        silu(&conv_out)
    }

    fn forward(&self, h: &MlxArray, mut cache: Option<&mut Mamba2Cache>) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(h);
        let b = shape[0];
        let l = shape[1];
        let num_heads = self.num_heads as i32;
        let head_per = self.head_dim as i32;
        let intermediate = self.intermediate_size as i32;
        let d_state = self.ssm_state_size as i32;
        let dt_dim = self.dt_dim as i32;

        // in_proj -> reshape [b, l, num_heads, 2*head_dim] -> split z, x.
        let zx = self.in_proj.forward(h);
        let zx = mlxcel_core::reshape(&zx, &[b, l, num_heads, 2 * head_per]);
        let z = slice_axis(&zx, -1, 0, head_per);
        let x = slice_axis(&zx, -1, head_per, 2 * head_per);
        let z_flat = mlxcel_core::reshape(&z, &[b, l, intermediate]);
        let x_flat = mlxcel_core::reshape(&x, &[b, l, intermediate]);

        // Depthwise causal conv over x, then SiLU.
        let conv_x = self.conv(&x_flat, cache.as_deref_mut());

        // B, C, dt come from a post-conv projection (PLaMo 2 specific).
        let bcdt = self.bcdt_proj.forward(&conv_x);
        let b_raw = slice_axis(&bcdt, -1, 0, d_state);
        let c_raw = slice_axis(&bcdt, -1, d_state, 2 * d_state);
        let dt_raw = slice_axis(&bcdt, -1, 2 * d_state, 2 * d_state + dt_dim);

        // Per-branch RMSNorm (plain, no offset; weights default to ones).
        let dt_normed =
            mlxcel_core::fast_rms_norm(&dt_raw, &self.dt_norm_weight, self.rms_norm_eps);
        let b_normed = mlxcel_core::fast_rms_norm(&b_raw, &self.b_norm_weight, self.rms_norm_eps);
        let c_normed = mlxcel_core::fast_rms_norm(&c_raw, &self.c_norm_weight, self.rms_norm_eps);

        // dt_proj maps the normed dt to per-head deltas.
        let dt = self.dt_proj.forward(&dt_normed);

        // SSD-SSM scan. Fused Metal kernel for single-token decode with state;
        // graph path (float32-hardened) for prefill and the first token.
        let ssm_state_ref = cache
            .as_ref()
            .and_then(|c| c.ssm_state.as_ref())
            .and_then(|s| s.as_ref());

        let (y, new_state) = if l == 1 && mlxcel_core::ssm_kernel_available() {
            if let Some(state) = ssm_state_ref {
                self.ssm_step_kernel(&conv_x, &b_normed, &c_normed, &dt, state)
            } else {
                self.ssm_step(&conv_x, &b_normed, &c_normed, &dt, ssm_state_ref)
            }
        } else {
            self.ssm_step(&conv_x, &b_normed, &c_normed, &dt, ssm_state_ref)
        };

        if let Some(c) = cache {
            c.ssm_state = Some(new_state);
        }

        let y = mlxcel_core::reshape(&y, &[b, l, intermediate]);

        // z gate: swiglu(z, y) = silu(z) * y, then out_proj.
        let gated = mlxcel_core::compiled_swiglu_activation(&z_flat, &y);
        let result = self.out_proj.forward(&gated);

        // Materialize at a clean dtype boundary ONLY where MLX dispatches its
        // NAx GEMM kernels: on M5 Max those kernels can fuse the lazy
        // float32/float16 SSM graph into NaN within one Metal command buffer.
        // The gate is MLX's own NAX flag rather than the sysctl brand string
        // (`is_m5_neural_accelerator`), because the failure belongs to the
        // kernel MLX picks, and the two views disagree on some hosts (#2806,
        // #3123); gating on the brand string left the boundary off on hosts
        // that run NAx. Elsewhere this per-layer sync is pure decode-throughput
        // loss (it blocks cross-layer pipelining), so skip it.
        if mlxcel_core::hardware::mlx_nax_available() {
            mlxcel_core::eval(&result);
        }
        result
    }

    /// Float32-hardened SSD-SSM scan (prefill and first-token path).
    ///
    /// Promotes `x`, `B`, `C`, and `dt` to float32 before the matmuls: the dot
    /// products over `ssm_state_size` can overflow float16, and mixed
    /// float32xfloat16 multiplies NaN on M5 Max NAx kernels. The `dt` here is
    /// the per-head `dt_proj` output; `compute_dt` (softplus(dt + dt_bias) then
    /// clip to `time_step_limit`) runs inside this scan, matching `ssm_update`.
    fn ssm_step(
        &self,
        hidden_states: &MlxArray,
        b: &MlxArray,
        c: &MlxArray,
        dt: &MlxArray,
        state: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(hidden_states);
        let batch = shape[0];
        let seq_len = shape[1];

        let x = mlxcel_core::reshape(
            hidden_states,
            &[batch, seq_len, self.num_heads as i32, self.head_dim as i32],
        );
        let b = mlxcel_core::reshape(
            b,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );
        let c = mlxcel_core::reshape(
            c,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );

        // Chunked over `SSD_CHUNK_SIZE` tokens, so the quadratic surrogate
        // attention is bounded by the chunk rather than the prefill piece
        // (#3073). The scan schedules its own output once more than
        // `SSD_SCHEDULE_TOKENS` tokens have accumulated; the evaluation of the
        // result below is the one this family always had.
        let (y, next_state) = chunked_ssd_scan(
            &x,
            &self.a_log,
            &b,
            &c,
            &self.d_param,
            dt,
            &self.dt_bias,
            state,
            self.time_step_limit,
            SSD_CHUNK_SIZE,
            SsdEval::ScheduleEvery(SSD_SCHEDULE_TOKENS),
        );
        mlxcel_core::eval(&y);
        mlxcel_core::eval(&next_state);
        (y, next_state)
    }

    /// Fused single-token decode scan via the SSM Metal kernel. The kernel
    /// applies `compute_dt` internally, so the per-head `dt` (the `dt_proj`
    /// output) and `dt_bias` are passed through alongside the time-step limits.
    fn ssm_step_kernel(
        &self,
        hidden_states: &MlxArray,
        b: &MlxArray,
        c: &MlxArray,
        dt: &MlxArray,
        state: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(hidden_states);
        let batch = shape[0];
        let seq_len = shape[1];

        let x = mlxcel_core::reshape(
            hidden_states,
            &[batch, seq_len, self.num_heads as i32, self.head_dim as i32],
        );
        let b = mlxcel_core::reshape(
            b,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );
        let c = mlxcel_core::reshape(
            c,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );

        let mut output = mlxcel_core::UniquePtr::null();
        let mut next_state = mlxcel_core::UniquePtr::null();

        mlxcel_core::ssm_update_kernel(
            &x,
            &self.a_log,
            &b,
            &c,
            &self.d_param,
            dt,
            &self.dt_bias,
            state,
            self.time_step_limit.0,
            self.time_step_limit.1,
            &mut output,
            &mut next_state,
        )
        .expect("ssm_kernel_available() reported a port, so the launcher must not refuse");

        (output, next_state)
    }
}

// PLaMo 2 attention (fused qkv, weight=None Q/K norm + per-head scale, RoPE, GQA).

struct Plamo2Attention {
    qkv_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    q_weight: UniquePtr<MlxArray>,
    k_weight: UniquePtr<MlxArray>,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    q_dim: i32,
    k_dim: i32,
    v_dim: i32,
    scale: f32,
    rope_base: f32,
}

impl SplitAttention for Plamo2Attention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
        }
    }
    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (
            mlxcel_core::fast_rope_batched(q, self.head_dim, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.head_dim, false, self.rope_base, 1.0, offsets),
        )
    }
    fn qk_norm_heads(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let q = self.qk_norm_scale(
            &mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]),
            &self.q_weight,
        );
        let k = self.qk_norm_scale(
            &mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]),
            &self.k_weight,
        );
        (
            mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]),
            mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]),
        )
    }
}

impl Plamo2Attention {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let qkv = self.qkv_proj.forward(x);
        let q = slice_axis(&qkv, -1, 0, self.q_dim);
        let k = slice_axis(&qkv, -1, self.q_dim, self.q_dim + self.k_dim);
        let v = slice_axis(
            &qkv,
            -1,
            self.q_dim + self.k_dim,
            self.q_dim + self.k_dim + self.v_dim,
        );
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, 1, 0)
            .expect("valid batched attention metadata");
        self.o_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
    }

    /// RMSNorm over `head_dim` with `weight=None` (a ones vector), then multiply
    /// by the per-head learned scale `weight[:, None]` (shape
    /// `[heads, 1, head_dim]`). Input `x` is `[batch, heads, seq, head_dim]`.
    fn qk_norm_scale(&self, x: &MlxArray, weight: &MlxArray) -> UniquePtr<MlxArray> {
        let xd = mlxcel_core::array_dtype(x);
        let ones_w = mlxcel_core::ones(&[self.head_dim], xd);
        // The reference hardcodes eps = 1e-6 for the Q/K norm.
        let normed = mlxcel_core::fast_rms_norm(x, &ones_w, 1e-6);
        let w = mlxcel_core::reshape(weight, &[-1, 1, self.head_dim]);
        let w = if mlxcel_core::array_dtype(&w) == xd {
            w
        } else {
            mlxcel_core::astype(&w, xd)
        };
        mlxcel_core::multiply(&normed, &w)
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let qkv = self.qkv_proj.forward(x);
        let q = slice_axis(&qkv, -1, 0, self.q_dim);
        let k = slice_axis(&qkv, -1, self.q_dim, self.q_dim + self.k_dim);
        let v = slice_axis(
            &qkv,
            -1,
            self.q_dim + self.k_dim,
            self.q_dim + self.k_dim + self.v_dim,
        );

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        // weight=None RMSNorm over head_dim, then per-head learned scale.
        let q = self.qk_norm_scale(&q, &self.q_weight);
        let k = self.qk_norm_scale(&k, &self.k_weight);

        let offset = cache.offset;
        let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // A mask-less multi-token forward is a single-row prefill whose
        // causality MLX's causal mode supplies (`prefill_causal_mask`, #3072).
        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(&q, &cache_k, &cache_v, self.scale, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }
}

// SwiGLU MLP with a fused gate_up projection.

struct Plamo2MLP {
    gate_up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    intermediate_size: i32,
}

impl Plamo2MLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate_up = self.gate_up_proj.forward(x);
        let gate = slice_axis(&gate_up, -1, 0, self.intermediate_size);
        let up = slice_axis(
            &gate_up,
            -1,
            self.intermediate_size,
            2 * self.intermediate_size,
        );
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Per-layer mixer (Mamba OR attention).

enum Plamo2Mixer {
    Mamba(Plamo2Mamba),
    Attention(Plamo2Attention),
}

// Decoder layer: normformer-style double norm around the mixer and the MLP.

struct Plamo2DecoderLayer {
    mixer: Plamo2Mixer,
    mlp: Plamo2MLP,
    pre_mixer_norm: RMSNorm,
    post_mixer_norm: RMSNorm,
    pre_mlp_norm: RMSNorm,
    post_mlp_norm: RMSNorm,
}

impl Plamo2DecoderLayer {
    fn is_attention(&self) -> bool {
        matches!(self.mixer, Plamo2Mixer::Attention(_))
    }

    fn make_cache(&self) -> Plamo2LayerCache {
        match self.mixer {
            Plamo2Mixer::Mamba(_) => Plamo2LayerCache::Mamba(Mamba2Cache::new()),
            Plamo2Mixer::Attention(_) => Plamo2LayerCache::Attention(KVCache::new()),
        }
    }

    fn forward(
        &self,
        h: &MlxArray,
        cache: &mut Plamo2LayerCache,
        attn_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Mixer with a pre- and a post-norm (the offsets are folded into each
        // norm weight). `make_caches` pairs each cache kind with its mixer, so
        // the cross combinations never occur.
        let normed = self.pre_mixer_norm.forward(h);
        let mixer_out = match (&self.mixer, cache) {
            (Plamo2Mixer::Mamba(m), Plamo2LayerCache::Mamba(mc)) => m.forward(&normed, Some(mc)),
            (Plamo2Mixer::Attention(a), Plamo2LayerCache::Attention(kv)) => {
                a.forward(&normed, kv, attn_mask)
            }
            _ => unreachable!("PLaMo 2 layer cache kind does not match its mixer"),
        };
        let mixer_out = self.post_mixer_norm.forward(&mixer_out);
        let h = mlxcel_core::add(h, &mixer_out);

        // MLP with a pre- and a post-norm.
        let normed = self.pre_mlp_norm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        let mlp_out = self.post_mlp_norm.forward(&mlp_out);
        mlxcel_core::add(&h, &mlp_out)
    }
}

// Per-layer cache: Mamba2 conv/ssm state for Mamba layers, KV for attention.

pub enum Plamo2LayerCache {
    Mamba(Mamba2Cache),
    Attention(KVCache),
}

impl Plamo2LayerCache {
    fn offset(&self) -> i32 {
        match self {
            Plamo2LayerCache::Mamba(_) => 0,
            Plamo2LayerCache::Attention(kv) => kv.offset,
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            Plamo2LayerCache::Mamba(mamba) => {
                mamba.snapshot_into(snapshot, &format!("{prefix}.mamba"));
            }
            Plamo2LayerCache::Attention(kv) => {
                push_optional(snapshot, format!("{prefix}.attn.keys"), &kv.keys);
                push_optional(snapshot, format!("{prefix}.attn.values"), &kv.values);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            Plamo2LayerCache::Mamba(mamba) => {
                mamba.restore_from(snapshot, &format!("{prefix}.mamba"));
            }
            Plamo2LayerCache::Attention(kv) => {
                kv.keys = restore_optional(snapshot, format!("{prefix}.attn.keys"));
                kv.values = restore_optional(snapshot, format!("{prefix}.attn.values"));
                kv.offset = snapshot.token_len() as i32;
            }
        }
    }
}

const PLAMO2_MAMBA_SLOTS: [&str; 2] = ["conv_state", "ssm_state"];

pub(crate) const PLAMO2_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "plamo2",
    label: "PLaMo 2",
    encoding: LayerStateEncoding::RecurrentHybrid {
        attention: Some("attn"),
        attention_modes: false,
        rotating: None,
        recurrent: Some("mamba"),
        skip_empty_index: false,
    },
};

impl LayerStateCodec for Plamo2LayerCache {
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String> {
        if matches!(layer, LayerState::Kv(_) | LayerState::Recurrent(_)) {
            Ok(())
        } else {
            Err(format!(
                "PLaMo 2 forward over a {} layer {layer_idx}: expected full or recurrent state",
                layer.storage_name()
            ))
        }
    }

    fn take_from_layer_state(layer: &mut LayerState) -> Self {
        match layer {
            LayerState::Recurrent(state) => Plamo2LayerCache::Mamba(Mamba2Cache {
                conv_state: state.take(PLAMO2_MAMBA_SLOTS[0]),
                ssm_state: state.take(PLAMO2_MAMBA_SLOTS[1]),
            }),
            _ => match std::mem::replace(layer, LayerState::Empty) {
                LayerState::Kv(kv) => Plamo2LayerCache::Attention(kv),
                _ => unreachable!("every layer was checked above"),
            },
        }
    }

    fn return_to_layer_state(self, layer: &mut LayerState) {
        match (layer, self) {
            (LayerState::Recurrent(state), Plamo2LayerCache::Mamba(mc)) => {
                state.put(PLAMO2_MAMBA_SLOTS[0], mc.conv_state);
                state.put(PLAMO2_MAMBA_SLOTS[1], mc.ssm_state);
            }
            (layer, Plamo2LayerCache::Attention(kv)) => *layer = LayerState::Kv(kv),
            (layer, Plamo2LayerCache::Mamba(mc)) => {
                let mut state = RecurrentState::with_slots(&PLAMO2_MAMBA_SLOTS);
                state.put(PLAMO2_MAMBA_SLOTS[0], mc.conv_state);
                state.put(PLAMO2_MAMBA_SLOTS[1], mc.ssm_state);
                *layer = LayerState::Recurrent(state);
            }
        }
    }
}

// PLaMo 2 model.

pub struct Plamo2Model {
    config: ModelArgs,
    embed_tokens: UnifiedEmbedding,
    layers: Vec<Plamo2DecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    eos_token_ids: Vec<i32>,
    fallback: RefCell<Vec<Plamo2LayerCache>>,
}

impl Plamo2Model {
    fn forward_native_decode(
        &self,
        input: &MlxArray,
        rows: &mut [Vec<Plamo2LayerCache>],
    ) -> UniquePtr<MlxArray> {
        // Preflight every recurrent layer before changing any row's state.
        let uniform = (0..self.layers.len()).all(|layer| {
            let recurrent: Vec<_> = rows
                .iter()
                .filter_map(|row| match &row[layer] {
                    Plamo2LayerCache::Mamba(c) => Some(c),
                    Plamo2LayerCache::Attention(_) => None,
                })
                .collect();
            optional_rows_uniform(
                &recurrent
                    .iter()
                    .map(|c| c.conv_state.as_deref())
                    .collect::<Vec<_>>(),
            ) && optional_rows_uniform(
                &recurrent
                    .iter()
                    .map(|c| c.ssm_state.as_deref())
                    .collect::<Vec<_>>(),
            )
        });
        if !uniform {
            let outputs: Vec<_> = rows
                .iter_mut()
                .enumerate()
                .map(|(i, caches)| {
                    let row = mlxcel_core::slice(input, &[i as i32, 0], &[i as i32 + 1, 1]);
                    self.forward_with_caches(&row, caches)
                })
                .collect();
            return mlxcel_core::concatenate_many(
                &outputs
                    .iter()
                    .map(|x| x.as_ref().unwrap())
                    .collect::<Vec<_>>(),
                0,
            );
        }
        let batch = rows.len();
        let mut h = self.embed_tokens.forward(input);
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = layer.pre_mixer_norm.forward(&h);
            let mixer = match &layer.mixer {
                Plamo2Mixer::Mamba(m) => {
                    let states: Vec<_> = rows
                        .iter()
                        .map(|row| match &row[i] {
                            Plamo2LayerCache::Mamba(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    let mut state = stack_mamba2(&states).expect("preflighted recurrent states");
                    let output = m.forward(&normed, Some(&mut state));
                    for (row, state) in rows.iter_mut().zip(split_mamba2(&state, batch)) {
                        row[i] = Plamo2LayerCache::Mamba(state);
                    }
                    output
                }
                Plamo2Mixer::Attention(a) => {
                    let mut kv: Vec<_> = rows
                        .iter_mut()
                        .map(|row| match &mut row[i] {
                            Plamo2LayerCache::Attention(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    a.forward_batched_decode(&normed, &mut kv)
                }
            };
            h = mlxcel_core::add(&h, &layer.post_mixer_norm.forward(&mixer));
            let normed = layer.pre_mlp_norm.forward(&h);
            let mlp = layer.mlp.forward(&normed);
            h = mlxcel_core::add(&h, &layer.post_mlp_norm.forward(&mlp));
        }
        let h = self.norm.forward(&h);
        if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// RoPE base of every attention layer, in layer order (test hook for the
    /// per-layer `rope_theta` / `rope_local_theta` selection).
    #[cfg(test)]
    pub(crate) fn attention_rope_bases(&self) -> Vec<(usize, f32)> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, layer)| match &layer.mixer {
                Plamo2Mixer::Attention(attn) => Some((i, attn.rope_base)),
                Plamo2Mixer::Mamba(_) => None,
            })
            .collect()
    }

    pub fn make_caches(&self) -> Vec<Plamo2LayerCache> {
        self.layers.iter().map(|l| l.make_cache()).collect()
    }

    fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [Plamo2LayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(inputs, caches, None)
    }

    /// [`Self::forward_with_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). Every layer still runs over all rows, so the
    /// recurrent and KV state advance exactly as in the full forward.
    fn forward_rows_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [Plamo2LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_rows(self.embed_tokens.forward(inputs), caches, row)
    }

    /// The decoder stack from a `[B, T, hidden]` input hidden state: the token
    /// embedding lookup for the text path, or caller-supplied embeddings for
    /// the VLM prefill (issue #1380). Everything after the lookup (mask, Mamba
    /// conv/SSM state, norm, head) is shared, so injecting `embed_tokens(ids)`
    /// reproduces the token path exactly.
    fn forward_hidden_rows(
        &self,
        mut h: UniquePtr<MlxArray>,
        caches: &mut [Plamo2LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Single causal mask anchored on the first attention layer's offset.
        // Mamba layers stay causal via conv left-padding + the SSD `tril`, so
        // they need no mask on the single-sequence path. A single row leaves
        // causality to MLX's causal mode where MLX fuses it (#3072).
        let attn_offset = caches
            .iter()
            .find(|c| matches!(c, Plamo2LayerCache::Attention(_)))
            .map(|c| c.offset())
            .unwrap_or(0);
        let attn_mask = self
            .layers
            .iter()
            .find_map(|layer| match &layer.mixer {
                Plamo2Mixer::Attention(attn) => Some(PrefillAttention::new(
                    attn.num_heads as usize,
                    attn.num_kv_heads as usize,
                    attn.head_dim as usize,
                )),
                _ => None,
            })
            .and_then(|attention| {
                let dtype = mlxcel_core::array_dtype(&h);
                prefill_causal_mask(seq_len, attn_offset, shape[0], attention, dtype)
            });

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let mask = if layer.is_attention() {
                attn_mask.as_deref()
            } else {
                None
            };
            h = layer.forward(&h, cache, mask);
        }

        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        // Tied embeddings unless an explicit `lm_head` was loaded. No logit
        // multiplier (PLaMo 2 applies none).
        if let Some(ref head) = self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn load(model_path: &str) -> Result<(Self, ModelArgs), String> {
        let model_dir = Path::new(model_path);
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(args.clone(), weights)?;
        Ok((model, args))
    }

    /// Build from owned weights. Applies the PLaMo 2 conv-orientation sanitize
    /// internally so every load path produces the same canonical layout.
    pub fn from_weights(args: ModelArgs, weights: WeightMap) -> Result<Self, String> {
        let weights = sanitize_weights(weights);

        let gs = args.group_size();
        let bits = args.bits();
        let eps = args.rms_norm_eps;

        let embed_tokens =
            UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", gs, bits)?;

        let num_heads = args.mamba_num_heads;
        let head_dim = args.head_dim();
        let intermediate = args.mamba_intermediate();
        let d_state = args.mamba_d_state;
        let dt_dim = args.dt_dim();

        let attn_head_dim = args.head_dim() as i32;
        let q_dim = (args.num_attention_heads * args.head_dim()) as i32;
        let k_dim = (args.num_key_value_heads * args.head_dim()) as i32;
        let post_mixer_offset = post_mixer_norm_offset();
        let post_mlp_offset = post_mlp_norm_offset();

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            // `model.layers.layers.{i}` (PlamoModel.layers is the PlamoDecoder,
            // whose `.layers` is the list of blocks).
            let prefix = format!("model.layers.layers.{i}");
            let mixer_prefix = format!("{prefix}.mixer");

            let mixer = if args.is_mamba(i) {
                let conv_weight =
                    get_weight_copy(&weights, &format!("{mixer_prefix}.conv1d.weight"))?;
                let in_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.in_proj"),
                    gs,
                    bits,
                )?;
                let bcdt_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.bcdt_proj"),
                    gs,
                    bits,
                )?;
                let dt_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.dt_proj"),
                    gs,
                    bits,
                )?;
                let out_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.out_proj"),
                    gs,
                    bits,
                )?;

                Plamo2Mixer::Mamba(Plamo2Mamba {
                    num_heads,
                    head_dim,
                    intermediate_size: intermediate,
                    ssm_state_size: d_state,
                    dt_dim,
                    conv_kernel_size: args.mamba_d_conv,
                    n_groups: 1,
                    rms_norm_eps: eps,
                    // PLaMo 2 passes no explicit time-step limit, so the
                    // `ssm_update` default `(0.001, 100.0)` applies (not the
                    // open `(0, +inf)` used by Falcon-H1).
                    time_step_limit: (0.001, 100.0),
                    in_proj,
                    conv_weight,
                    bcdt_proj,
                    dt_proj,
                    out_proj,
                    dt_norm_weight: get_weight_copy(
                        &weights,
                        &format!("{mixer_prefix}.dt_norm_weight"),
                    )?,
                    b_norm_weight: get_weight_copy(
                        &weights,
                        &format!("{mixer_prefix}.B_norm_weight"),
                    )?,
                    c_norm_weight: get_weight_copy(
                        &weights,
                        &format!("{mixer_prefix}.C_norm_weight"),
                    )?,
                    a_log: get_weight_copy(&weights, &format!("{mixer_prefix}.A_log"))?,
                    d_param: get_weight_copy(&weights, &format!("{mixer_prefix}.D"))?,
                    dt_bias: get_weight_copy(&weights, &format!("{mixer_prefix}.dt_bias"))?,
                })
            } else {
                let qkv_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.qkv_proj"),
                    gs,
                    bits,
                )?;
                let o_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mixer_prefix}.o_proj"),
                    gs,
                    bits,
                )?;
                Plamo2Mixer::Attention(Plamo2Attention {
                    qkv_proj,
                    o_proj,
                    q_weight: get_weight_copy(&weights, &format!("{mixer_prefix}.q_weight"))?,
                    k_weight: get_weight_copy(&weights, &format!("{mixer_prefix}.k_weight"))?,
                    num_heads: args.num_attention_heads as i32,
                    num_kv_heads: args.num_key_value_heads as i32,
                    head_dim: attn_head_dim,
                    q_dim,
                    k_dim,
                    v_dim: k_dim,
                    scale: (args.head_dim() as f32).powf(-0.5),
                    rope_base: args.rope_base(i),
                })
            };

            let mlp = Plamo2MLP {
                gate_up_proj: UnifiedLinear::from_weights(
                    &weights,
                    &format!("{prefix}.mlp.gate_up_proj"),
                    gs,
                    bits,
                )?,
                down_proj: UnifiedLinear::from_weights(
                    &weights,
                    &format!("{prefix}.mlp.down_proj"),
                    gs,
                    bits,
                )?,
                intermediate_size: args.intermediate_size as i32,
            };

            let pre_mixer_norm = offset_rms_norm(
                &weights,
                &format!("{prefix}.pre_mixer_norm.weight"),
                eps,
                PRE_MIXER_NORM_OFFSET,
            )?;
            let post_mixer_norm = offset_rms_norm(
                &weights,
                &format!("{prefix}.post_mixer_norm.weight"),
                eps,
                post_mixer_offset,
            )?;
            let pre_mlp_norm = offset_rms_norm(
                &weights,
                &format!("{prefix}.pre_mlp_norm.weight"),
                eps,
                PRE_MLP_NORM_OFFSET,
            )?;
            let post_mlp_norm = offset_rms_norm(
                &weights,
                &format!("{prefix}.post_mlp_norm.weight"),
                eps,
                post_mlp_offset,
            )?;

            layers.push(Plamo2DecoderLayer {
                mixer,
                mlp,
                pre_mixer_norm,
                post_mixer_norm,
                pre_mlp_norm,
                post_mlp_norm,
            });
        }

        let norm = offset_rms_norm(&weights, "model.norm.weight", eps, FINAL_NORM_OFFSET)?;

        // Tied embeddings unless the checkpoint ships an explicit `lm_head`.
        let lm_head = if !args.tie_word_embeddings && weights.contains_key("lm_head.weight") {
            Some(UnifiedLinear::from_weights(&weights, "lm_head", gs, bits)?)
        } else {
            None
        };

        let internal_caches: Vec<Plamo2LayerCache> =
            layers.iter().map(|l| l.make_cache()).collect();
        let eos_token_ids = args.eos_token_ids();

        Ok(Self {
            config: args,
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids,
            fallback: RefCell::new(internal_caches),
        })
    }
}

// Weight sanitize.
//
// Depthwise conv weight orientation only. PyTorch stores `conv1d.weight` as
// `[channels, 1, d_conv]`; MLX/mlxcel wants `[channels, d_conv, 1]`. The
// `plamo-2-1b` checkpoint is already MLX-layout (`shape[-1] == 1`), so this is a
// no-op there but keeps raw HF exports loadable. The orientation comes from the
// shared shape rule the OpenXLA checkpoint check reads too (#4191).
fn sanitize_weights(mut weights: WeightMap) -> WeightMap {
    let conv_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("conv1d.weight"))
        .cloned()
        .collect();
    for k in conv_keys {
        if let Some(v) = weights.get(&k) {
            let shape = mlxcel_core::array_shape(v);
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            let torch = match mlxcel_model_spec::layout::depthwise_conv_orientation(&dims) {
                Some(orientation) => {
                    orientation == mlxcel_model_spec::layout::ConvOrientation::Torch
                }
                // Not a rank-3 depthwise shape: keep the historical rule.
                None => shape.len() >= 3 && shape[shape.len() - 1] != 1,
            };
            if torch {
                let transposed = mlxcel_core::swap_axes(v, -1, -2);
                weights.insert(k, transposed);
            }
        }
    }
    weights
}

/// Load a norm weight and fold the additive offset into it so the standard
/// [`RMSNorm`] (`x_normed * weight`) reproduces `rms_norm(x, weight + offset)`.
///
/// Used by: PLaMo 2, PLaMo 3 (`plamo3_layers`, which shares the offsets above).
pub(crate) fn offset_rms_norm(
    weights: &WeightMap,
    name: &str,
    eps: f32,
    offset: f32,
) -> Result<RMSNorm, String> {
    let weight = get_weight_copy(weights, name)?;
    let dtype = mlxcel_core::array_dtype(&weight);
    let offset_arr = mlxcel_core::full_f32(&[1], offset, dtype);
    let folded = mlxcel_core::add(&weight, &offset_arr);
    Ok(RMSNorm::new(folded, eps))
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for Plamo2Model {
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| match &layer.mixer {
                    Plamo2Mixer::Attention(_) => LayerStateKind::Full,
                    Plamo2Mixer::Mamba(_) => LayerStateKind::Recurrent,
                })
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            self.layers
                .iter()
                .map(|layer| match &layer.mixer {
                    Plamo2Mixer::Attention(_) => LayerState::Kv(KVCache::new()),
                    Plamo2Mixer::Mamba(_) => {
                        LayerState::Recurrent(RecurrentState::with_slots(&PLAMO2_MAMBA_SLOTS))
                    }
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(PLAMO2_LAYER_STATE_SNAPSHOT)
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        check_forward_rows("PLaMo 2", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            let mut caches = LentStates::<Plamo2LayerCache>::take(state)?;
            let h = match request.input_embeddings {
                Some(embeddings) => mlxcel_core::copy(embeddings),
                None => self.embed_tokens.forward(request.input_ids),
            };
            return Ok(self.forward_hidden_rows(h, &mut caches, request.last_pos));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "PLaMo 2 forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentStates<'_, Plamo2LayerCache>> = rows
            .iter_mut()
            .map(|state| LentStates::<Plamo2LayerCache>::take(state))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<Plamo2LayerCache>> =
            lent.iter_mut().map(LentStates::take_vec).collect();
        let logits = if shape[1] != 1 || request.mask.is_some() {
            let outputs: Vec<_> = typed
                .iter_mut()
                .enumerate()
                .map(|(i, cache)| {
                    let row = mlxcel_core::slice(
                        request.input_ids,
                        &[i as i32, 0],
                        &[i as i32 + 1, shape[1]],
                    );
                    self.forward_with_caches(&row, cache)
                })
                .collect();
            mlxcel_core::concatenate_many(&outputs.iter().map(|x| &**x).collect::<Vec<_>>(), 0)
        } else {
            self.forward_native_decode(request.input_ids, &mut typed)
        };
        for (row, caches) in lent.iter_mut().zip(typed) {
            row.replace(caches);
        }
        Ok(logits)
    }

    fn forward_batched(
        &self,
        input: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input, None, caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input: &MlxArray,
        ids: Option<&[SequenceId]>,
        caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = crate::models::ssm_layer_state::check_legacy_batched_with_ids(
            "PLaMo 2",
            input,
            ids,
            caches.len(),
        );
        if caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = Plamo2Model::make_caches(self);
        (0..self.config.num_hidden_layers)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Attention layers keep an FP16 `KVCache`; Mamba layers none.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.config.num_hidden_layers, |idx| {
            match self.layers.get(idx).map(|layer| &layer.mixer) {
                Some(Plamo2Mixer::Attention(_)) => LayerStateKind::Full,
                _ => LayerStateKind::Recurrent,
            }
        })
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Padding tokens corrupt the Mamba conv/ssm recurrent state.
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = Plamo2Model::make_caches(self);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("PLaMo 2", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let Some(embeddings) = input_embeddings else {
            return self.forward(input_ids, caches, mask);
        };
        let mut fallback = self.fallback.borrow_mut();
        self.forward_hidden_rows(mlxcel_core::copy(embeddings), &mut fallback, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("PLaMo 2", id);
        }
        self.forward_with_embeddings(input_ids, input_embeddings, caches, mask)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if let Some(id) = seq_id {
            refuse_sequence_id("PLaMo 2", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        let h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.embed_tokens.forward(input_ids),
        };
        Some(self.forward_hidden_rows(h, &mut fallback, Some(last_pos)))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }
}
