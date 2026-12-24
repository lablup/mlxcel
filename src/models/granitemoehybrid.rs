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

//! IBM Granite 4.x: interleaved Mamba2 (SSM) + attention hybrid with the Granite
//! scalar multipliers.
//!
//! Each `GraniteMoeHybridLayer` is EITHER a Mamba2 mixer OR a GQA attention
//! mixer, chosen by `layer_types[i] in {"mamba", "attention"}` (interleaved,
//! like PLaMo 2 / LFM2 / Nemotron-H, NOT the parallel both-per-layer Falcon-H1
//! block). The block applies the four Granite multipliers verbatim from the
//! reference:
//!
//! ```text
//! residual = x; h = input_layernorm(x)
//! h = mamba(h, cache)  OR  self_attn(h, mask, cache)        // by layer_type
//! x = residual + h * residual_multiplier
//! residual = x; n = post_attention_layernorm(x)
//! ff = mlp(n)                                                // dense
//!   OR ff = block_sparse_moe(n) + shared_mlp(n)              // MoE
//! x = residual + ff * residual_multiplier
//! ```
//!
//! and at the model boundary: `h = embed_tokens(x) * embedding_multiplier`,
//! `attention_multiplier` is the SDPA scale (not `1/sqrt(head_dim)`), the final
//! `logits = (tied embed / lm_head)(h) / logits_scaling`.
//!
//! Mirrored from the mlx-lm reference:
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/granitemoehybrid.py
//!
//! ## Mode selection (`use_moe = num_local_experts > 0`)
//!
//! For a dense checkpoint (`granite-4.0-h-350m`, `num_local_experts == 0`) the
//! per-layer feed-forward is a standard SwiGLU `GraniteMoeHybridMLP`. For an MoE
//! checkpoint (`granite-4.0-h-tiny`, `tests/granitemoehybrid_moe_parity.rs`) the
//! feed-forward is `block_sparse_moe(x) + shared_mlp(x)`, where
//! `block_sparse_moe` routes through [`SwitchGLU`] with a softmax-over-top-k
//! gate and `shared_mlp` is an always-on fused gate/up SwiGLU.
//!
//! ## NoPE attention
//!
//! When `position_embedding_type == "nope"` (the granite-4.x default) the
//! attention applies NO RoPE; the KV cache offset is still tracked so the causal
//! mask stays anchored. Otherwise standard GQA with RoPE.
//!
//! ## Mamba2 mixer (adapted from [`super::falcon_h1`])
//!
//! The `in_proj` carries `gate / conv_input / dt` directly (standard Mamba2
//! layout), runs the depthwise causal conv + SiLU, splits `hidden / B / C`, and
//! runs the SSD scan (the float32-hardened graph path for prefill and the fused
//! Metal `ssm_update_kernel` for single-token decode, both shared with Falcon-H1
//! and PLaMo 2). Two Granite differences from Falcon-H1: the post-scan gate is
//! ALWAYS the gated RMSNorm (`GraniteMoeHybridRMSNormGated`), which gates BEFORE
//! a PLAIN full-weight `rms_norm` (no `n_groups` reshape), and an
//! absent `time_step_limit` means no `dt` clamp, as in transformers, where
//! mlx-lm clamps to `(0.001, 100.0)` (`GRANITE_HYBRID_TIME_STEP_LIMIT`).
//!
//! Because the Mamba2 conv/SSM state is recurrent (not per-token positional),
//! per-sequence state is stored as scheduler-owned `LayerState` (`Recurrent`
//! for Mamba layers, `Full` for attention layers) and native batched decode
//! stacks recurrent states while isolating attention histories per sequence.
//! Mixed initialized recurrent states use row fallback.

use super::recurrent_batch::*;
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
use super::switch_layers::{SwitchGLU, moe_weighted_sum};

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

// `remote = "Self"` turns the derive into the inherent `ModelArgs::deserialize`
// used by the hand-written `Deserialize` impl below, which first lifts a
// transformers 5 `rope_parameters.rope_theta` into the flat key (#2384,
// ml-explore/mlx-lm#1605).
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,

    // Granite scalar multipliers.
    pub embedding_multiplier: f32,
    pub attention_multiplier: f32,
    pub logits_scaling: f32,
    pub residual_multiplier: f32,

    /// Per-layer mixer selector: `"mamba"` or `"attention"`.
    pub layer_types: Vec<String>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_position_embedding_type")]
    pub position_embedding_type: String,

    // MoE parameters (optional; dense when `num_local_experts == 0`).
    #[serde(default)]
    pub num_local_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub shared_intermediate_size: usize,

    // Mamba2 mixer dimensions.
    #[serde(default = "default_d_conv")]
    pub mamba_d_conv: usize,
    #[serde(default = "default_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_n_heads")]
    pub mamba_n_heads: usize,
    #[serde(default = "default_d_head")]
    pub mamba_d_head: usize,
    #[serde(default = "default_n_groups")]
    pub mamba_n_groups: usize,
    #[serde(default = "default_true")]
    pub mamba_conv_bias: bool,
    #[serde(default)]
    pub mamba_proj_bias: bool,

    #[serde(
        default = "default_time_step_limit",
        deserialize_with = "super::mamba2::deserialize_time_step_limit"
    )]
    pub time_step_limit: (f32, f32),

    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

impl<'de> Deserialize<'de> for ModelArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        super::rope_utils::deserialize_lifting_rope_parameters(deserializer, ModelArgs::deserialize)
    }
}

fn default_rope_theta() -> f32 {
    10_000.0
}
fn default_position_embedding_type() -> String {
    "rope".to_string()
}
fn default_d_conv() -> usize {
    4
}
fn default_d_state() -> usize {
    128
}
fn default_n_heads() -> usize {
    128
}
fn default_d_head() -> usize {
    64
}
fn default_n_groups() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_time_step_limit() -> (f32, f32) {
    // Shared with the OpenXLA reader.
    mlxcel_model_spec::hybrid_layers::GRANITE_HYBRID_TIME_STEP_LIMIT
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

    /// Attention head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Mamba inner width: `mamba_n_heads * mamba_d_head`.
    pub fn mamba_intermediate(&self) -> usize {
        self.mamba_n_heads * self.mamba_d_head
    }

    /// `conv_dim = mamba_intermediate + 2 * n_groups * d_state` (the depthwise
    /// conv channels span the SSM hidden states plus the `B` and `C` projections).
    pub fn conv_dim(&self) -> usize {
        self.mamba_intermediate() + 2 * self.mamba_n_groups * self.mamba_d_state
    }

    /// `in_proj` output width: `gate (intermediate) + conv_input (conv_dim) + dt (n_heads)`.
    pub fn projection_size(&self) -> usize {
        self.mamba_intermediate() + self.conv_dim() + self.mamba_n_heads
    }

    /// Whether this checkpoint runs sparse-MoE feed-forward (`num_local_experts > 0`).
    pub fn use_moe(&self) -> bool {
        self.num_local_experts > 0
    }

    /// Whether attention applies RoPE. `position_embedding_type == "nope"`
    /// (the granite-4.x default) disables it.
    pub fn use_rope(&self) -> bool {
        self.position_embedding_type != "nope"
    }

    /// Whether layer `i` is a Mamba mixer (`layer_types[i] == "mamba"`).
    pub fn is_mamba_layer(&self, i: usize) -> bool {
        self.layer_types
            .get(i)
            .map(|t| t == "mamba")
            .unwrap_or(false)
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        // Granite 4.x checkpoints use the `<|end_of_text|>` id (100257).
        super::mamba::parse_eos_token_ids(&self.eos_token_id, 100257)
    }
}

// Gated RMSNorm (`GraniteMoeHybridRMSNormGated`).
//
// `rms_norm(swiglu(gate, y), weight, eps)` = gate BEFORE a PLAIN full-weight
// RMSNorm (no `n_groups` grouping, unlike the Falcon-H1 gated norm).
//
// Runs in the input dtype. It used to promote the whole computation to float32
// against a NaN seen on M5 Max, from a half-precision `x^2` sum.
//
// The promotion is removed on measurement, not on an argument that the fault is
// gone. #1718 fixed a bfloat16 reduction defect in the bridge's own helpers
// (`max_all`, `sum_all`, `mean_all` and their axis forms, all routed through
// `reduce_in_f32`), but this norm calls `mlx::core::fast::rms_norm` directly and
// does not pass through them, so that fix does not cover this site. What covers
// it is `tests/mamba2_hybrid_finite.rs`, which runs 250 forwards per checkpoint
// and passed 3 runs of 3 on both hosts with the promotion removed, plus a
// 3000-token needle recall on M5 Max where an overflow would show. If MLX
// changes that kernel, the measurement has to be repeated rather than inferred.
//
// What the promotion cost: every mixer step widened the residual stream to f32
// and each later matmul promoted its own weight to match.
struct GraniteMoeHybridRMSNormGated {
    weight: UniquePtr<MlxArray>,
    eps: f32,
    dim: i32,
}

impl GraniteMoeHybridRMSNormGated {
    fn forward(&self, y: &MlxArray, gate: &MlxArray) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(y);

        // swiglu(gate, y) = silu(gate) * y (gate applied before the norm).
        let gated = mlxcel_core::multiply(y, &silu(gate));

        // Full-weight RMSNorm (no grouping): normalize with a ones vector, then
        // multiply the learned weight. Every operand is already `dtype`, so the
        // result leaves in the dtype it arrived in with no cast.
        let ones = mlxcel_core::ones(&[self.dim], dtype);
        let normed = mlxcel_core::fast_rms_norm(&gated, &ones, self.eps);

        mlxcel_core::multiply(&self.weight, &normed)
    }
}

// Mamba2 mixer.

struct GraniteMoeHybridMamba2Mixer {
    num_heads: usize,
    ssm_state_size: usize,
    conv_kernel_size: usize,
    intermediate_size: usize,
    n_groups: usize,
    head_dim: usize,
    time_step_limit: (f32, f32),
    conv_dim: usize,

    conv_weight: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    in_proj: UnifiedLinear,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    d_param: UniquePtr<MlxArray>,
    norm: GraniteMoeHybridRMSNormGated,
    out_proj: UnifiedLinear,
}

impl GraniteMoeHybridMamba2Mixer {
    fn forward(
        &self,
        hidden_states: &MlxArray,
        mut cache: Option<&mut Mamba2Cache>,
    ) -> UniquePtr<MlxArray> {
        let projected = self.in_proj.forward(hidden_states);

        // Split into gate, conv_input, dt.
        let gate = slice_axis(&projected, -1, 0, self.intermediate_size as i32);
        let conv_input = slice_axis(
            &projected,
            -1,
            self.intermediate_size as i32,
            (self.intermediate_size + self.conv_dim) as i32,
        );
        let dt = slice_axis(
            &projected,
            -1,
            (self.intermediate_size + self.conv_dim) as i32,
            -1,
        );

        // Depthwise causal conv1d with left padding / cached state.
        let shape = mlxcel_core::array_shape(&conv_input);
        let batch = shape[0];
        let k = self.conv_kernel_size;

        let conv_state_ref = cache
            .as_ref()
            .and_then(|c| c.conv_state.as_ref())
            .and_then(|s| s.as_ref());

        let padded_input = if let Some(conv_st) = conv_state_ref {
            concatenate(conv_st, &conv_input, 1)
        } else {
            let conv_dtype = mlxcel_core::array_dtype(&conv_input);
            let pad_arr =
                mlxcel_core::zeros(&[batch, (k - 1) as i32, self.conv_dim as i32], conv_dtype);
            concatenate(&pad_arr, &conv_input, 1)
        };

        // Persist the trailing `k - 1` time steps as the next conv state.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded_input is not held until the caches are evaluated.
        if let Some(c) = cache.as_deref_mut() {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &padded_input,
                (k - 1) as i32,
            ));
        }

        let conv_out = mlxcel_core::conv1d(
            &padded_input,
            &self.conv_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = if let Some(ref b) = self.conv_bias {
            let b_reshaped = mlxcel_core::reshape(b, &[1, 1, -1]);
            mlxcel_core::add(&conv_out, &b_reshaped)
        } else {
            conv_out
        };
        let conv_output = silu(&conv_out);

        // Split conv output into hidden_states, B, C.
        let bc_size = (self.n_groups * self.ssm_state_size) as i32;
        let hidden_ssm = slice_axis(&conv_output, -1, 0, self.intermediate_size as i32);
        let b = slice_axis(
            &conv_output,
            -1,
            self.intermediate_size as i32,
            self.intermediate_size as i32 + bc_size,
        );
        let c = slice_axis(
            &conv_output,
            -1,
            self.intermediate_size as i32 + bc_size,
            -1,
        );

        // SSD-SSM scan. Fused Metal kernel for single-token decode with state;
        // graph path (float32-hardened) for prefill and the first token.
        let ssm_state_ref = cache
            .as_ref()
            .and_then(|c| c.ssm_state.as_ref())
            .and_then(|s| s.as_ref());

        let seq_len = shape[1];
        let (y, new_state) = if seq_len == 1 && mlxcel_core::ssm_kernel_available() {
            if let Some(state) = ssm_state_ref {
                self.ssm_step_kernel(&hidden_ssm, &b, &c, &dt, state)
            } else {
                self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
            }
        } else {
            self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
        };

        // The final state is not consumed by `y`, so on a long prefill it would
        // hold the scan's full-length inputs until the caches are evaluated.
        mlxcel_core::utils::schedule_prefill_state(&new_state, seq_len);
        if let Some(c) = cache {
            c.ssm_state = Some(new_state);
        }

        let y = mlxcel_core::reshape(&y, &[batch, seq_len, self.intermediate_size as i32]);

        // Gate the scan output through the always-on gated RMSNorm.
        let y_gated = self.norm.forward(&y, &gate);

        let result = self.out_proj.forward(&y_gated);

        // The M5 Max (Metal GPU Family 4) NaN workaround that used to force an
        // `eval` here is gone: measured on M5 Max with MLX pin 9a795735 it cost
        // 3.31x decode on Falcon-H1 and 2.24x on GraniteMoeHybrid while greedy
        // output stayed byte-identical with it removed, across short and long
        // prompts. `mamba2_hybrid_decode_is_finite` in
        // `tests/mamba2_hybrid_finite.rs` guards the regression it
        // was protecting against. CLAUDE.md "Apple Silicon precision".
        result
    }

    /// Float32-hardened SSD-SSM scan (prefill and first-token path). Mirrors the
    /// Falcon-H1 / PLaMo 2 scan; promotes `x`, `B`, `C`, `dt` to float32 before
    /// the matmuls to avoid float16 overflow and mixed-dtype NaN on M5 Max.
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
        // (#3073). No `eval` boundary at the end: the caller schedules
        // `next_state` with `async_eval` on a long prefill, and the scan only
        // schedules its own output once more than `SSD_SCHEDULE_TOKENS` tokens
        // have accumulated. The NaN risk this family carries is covered by
        // `tests/mamba2_hybrid_decode_finite.rs` (#1685).
        chunked_ssd_scan(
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
        )
    }

    /// Fused single-token decode scan via the SSM Metal kernel. The kernel
    /// applies `compute_dt` internally, so the raw `dt` and `dt_bias` are passed
    /// through alongside the time-step limits.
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

// Attention (GQA + optional RoPE; `attention_multiplier` SDPA scale, no Q/K norm).

struct GraniteMoeHybridAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    /// `Some(theta)` applies RoPE; `None` is the NoPE path
    /// (`position_embedding_type == "nope"`).
    rope_base: Option<f32>,
}

impl SplitAttention for GraniteMoeHybridAttention {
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
        match self.rope_base {
            Some(base) => (
                mlxcel_core::fast_rope_batched(q, self.head_dim, false, base, 1.0, offsets),
                mlxcel_core::fast_rope_batched(k, self.head_dim, false, base, 1.0, offsets),
            ),
            None => (mlxcel_core::copy(q), mlxcel_core::copy(k)),
        }
    }
}
impl GraniteMoeHybridAttention {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let metadata = BatchedAttentionMetadata::from_kv_caches(
            caches,
            &vec![1; caches.len()],
            &vec![0; caches.len()],
        )
        .expect("valid hybrid attention metadata");
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        self.o_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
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

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        // Apply RoPE only when not NoPE. The KV cache offset is tracked either
        // way (the causal mask is anchored on it).
        let (q, k) = if let Some(base) = self.rope_base {
            let offset = cache.offset;
            (
                mlxcel_core::fast_rope(&q, self.head_dim, false, base, 1.0, offset),
                mlxcel_core::fast_rope(&k, self.head_dim, false, base, 1.0, offset),
            )
        } else {
            (q, k)
        };

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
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

// Dense SwiGLU MLP (`GraniteMoeHybridMLP`).

pub(crate) struct GraniteMoeHybridMLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl GraniteMoeHybridMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Sparse MoE block (`block_sparse_moe`): softmax-over-top-k router + SwitchGLU.

pub(crate) struct GraniteMoeHybridMoE {
    pub(crate) router: UnifiedLinear,
    pub(crate) switch_mlp: SwitchGLU,
    top_k: i32,
    num_experts: i32,
}

impl GraniteMoeHybridMoE {
    /// Production forward: a single token takes the fused decode kernel
    /// (#268) whenever [`crate::models::switch_layers::fused_moe_enabled`]
    /// allows it (on by default; `MLXCEL_FUSED_MOE=0` forces the gather
    /// path).
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.forward_routed(x, crate::models::switch_layers::fused_moe_enabled())
    }

    /// [`Self::forward`] with the single-token routing decision passed in, so
    /// tests can drive each arm explicitly on any device. `try_fused` only
    /// permits the fused kernel: multi-token input and any config the kernel
    /// declines still take the gather path.
    pub(crate) fn forward_routed(&self, x: &MlxArray, try_fused: bool) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Router logits, then top-k selection via argpartition.
        let logits = self.router.forward(&x_flat);
        let kth = self.num_experts - self.top_k;
        let indices = mlxcel_core::argpartition(&logits, kth, -1);
        let indices_shape = mlxcel_core::array_shape(&indices);
        let topk_indices =
            mlxcel_core::slice(&indices, &[0, kth], &[indices_shape[0], indices_shape[1]]);

        // softmax over ONLY the top-k logits (precise = float32). This equals
        // softmax-over-all then renormalize over the top-k (norm_topk_prob).
        let topk_logits = mlxcel_core::take_along_axis(&logits, &topk_indices, -1);
        let topk_logits = mlxcel_core::astype(&topk_logits, mlxcel_core::dtype::FLOAT32);
        let scores = mlxcel_core::softmax(&topk_logits, -1);

        // Apply routed experts. Fused single-token decode kernel (#268) when
        // the caller's policy allows it (see `forward`); otherwise the proven
        // SwitchGLU + moe_weighted_sum path (also the automatic fallback when
        // the kernel does not support the config). Granite routes through softmax over
        // ONLY the top-k logits, which equals softmax-over-all then
        // renormalize over the top-k (norm_topk_prob), so `scores` already
        // carries the full combine weights the kernel needs; the launcher
        // casts scores to f32 itself. The shared expert joins outside this
        // block (the decoder layer sums it with the MoE output) and is
        // unchanged (issue #2245).
        let result = {
            let fused = if mlxcel_core::array_shape(&x_flat)[0] == 1 && try_fused {
                self.switch_mlp
                    .forward_fused_kernel(&x_flat, &topk_indices, &scores)
                    .map(|out| mlxcel_core::reshape(&out, &[1, hidden_dim]))
            } else {
                None
            };
            match fused {
                Some(out) => out,
                None => {
                    let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);
                    moe_weighted_sum(&expert_out, &scores, mlxcel_core::array_dtype(&x_flat))
                }
            }
        };

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }
}

// Shared dense expert (`shared_mlp`): fused gate/up SwiGLU, always summed with MoE.

pub(crate) struct GraniteMoeHybridSharedMLP {
    input_linear: UnifiedLinear,
    output_linear: UnifiedLinear,
    shared_intermediate: i32,
}

impl GraniteMoeHybridSharedMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate_up = self.input_linear.forward(x);
        let gate = slice_axis(&gate_up, -1, 0, self.shared_intermediate);
        let up = slice_axis(
            &gate_up,
            -1,
            self.shared_intermediate,
            2 * self.shared_intermediate,
        );
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.output_linear.forward(&activated)
    }
}

// Per-layer feed-forward: dense MLP, or MoE + shared MLP.

pub(crate) enum FeedForward {
    Dense(GraniteMoeHybridMLP),
    /// Dense feed-forward kept in the fused `shared_mlp` form (a single
    /// `input_linear` producing gate+up). Used for quantized dense checkpoints,
    /// where the fused quantized `input_linear` cannot be split into separate
    /// `mlp.gate_proj`/`up_proj` at load.
    DenseShared(GraniteMoeHybridSharedMLP),
    Moe {
        moe: GraniteMoeHybridMoE,
        shared: GraniteMoeHybridSharedMLP,
    },
}

impl FeedForward {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            FeedForward::Dense(mlp) => mlp.forward(x),
            FeedForward::DenseShared(shared) => shared.forward(x),
            FeedForward::Moe { moe, shared } => {
                let moe_out = moe.forward(x);
                let shared_out = shared.forward(x);
                mlxcel_core::add(&moe_out, &shared_out)
            }
        }
    }
}

// Per-layer mixer (Mamba OR attention).

enum Mixer {
    Mamba(GraniteMoeHybridMamba2Mixer),
    Attention(GraniteMoeHybridAttention),
}

// Decoder layer: input_layernorm -> mixer -> residual * mult;
//                post_attention_layernorm -> feed_forward -> residual * mult.

struct GraniteMoeHybridDecoderLayer {
    mixer: Mixer,
    feed_forward: FeedForward,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    residual_multiplier: f32,
}

impl GraniteMoeHybridDecoderLayer {
    fn is_attention(&self) -> bool {
        matches!(self.mixer, Mixer::Attention(_))
    }

    fn make_cache(&self) -> GraniteMoeHybridLayerCache {
        match self.mixer {
            Mixer::Mamba(_) => GraniteMoeHybridLayerCache::Mamba(Mamba2Cache::new()),
            Mixer::Attention(_) => GraniteMoeHybridLayerCache::Attention(KVCache::new()),
        }
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut GraniteMoeHybridLayerCache,
        attn_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Mixer. `make_caches` pairs each cache kind with its mixer, so the cross
        // combinations never occur.
        let normed = self.input_layernorm.forward(x);
        let mixer_out = match (&self.mixer, cache) {
            (Mixer::Mamba(m), GraniteMoeHybridLayerCache::Mamba(mc)) => {
                m.forward(&normed, Some(mc))
            }
            (Mixer::Attention(a), GraniteMoeHybridLayerCache::Attention(kv)) => {
                a.forward(&normed, kv, attn_mask)
            }
            _ => unreachable!("Granite layer cache kind does not match its mixer"),
        };
        let mixer_out = mlxcel_core::multiply_scalar(&mixer_out, self.residual_multiplier);
        let x = mlxcel_core::add(x, &mixer_out);

        // Feed-forward.
        let normed = self.post_attention_layernorm.forward(&x);
        let ff_out = self.feed_forward.forward(&normed);
        let ff_out = mlxcel_core::multiply_scalar(&ff_out, self.residual_multiplier);
        mlxcel_core::add(&x, &ff_out)
    }
}

// Per-layer cache: Mamba2 conv/ssm state for Mamba layers, KV for attention.

pub enum GraniteMoeHybridLayerCache {
    Mamba(Mamba2Cache),
    Attention(KVCache),
}

impl GraniteMoeHybridLayerCache {
    fn offset(&self) -> i32 {
        match self {
            GraniteMoeHybridLayerCache::Mamba(_) => 0,
            GraniteMoeHybridLayerCache::Attention(kv) => kv.offset,
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            GraniteMoeHybridLayerCache::Mamba(mamba) => {
                mamba.snapshot_into(snapshot, &format!("{prefix}.mamba"));
            }
            GraniteMoeHybridLayerCache::Attention(kv) => {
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
            GraniteMoeHybridLayerCache::Mamba(mamba) => {
                mamba.restore_from(snapshot, &format!("{prefix}.mamba"));
            }
            GraniteMoeHybridLayerCache::Attention(kv) => {
                kv.keys = restore_optional(snapshot, format!("{prefix}.attn.keys"));
                kv.values = restore_optional(snapshot, format!("{prefix}.attn.values"));
                kv.offset = snapshot.token_len() as i32;
            }
        }
    }
}

// Granite 4.x model.

/// Multi-depth visual injection for Granite 4 Vision: a per-target packed
/// feature tensor `(total_image_tokens, hidden)` added at image-token positions
/// right before the named decoder layer during prefill.
pub struct HybridInjection<'a> {
    /// `(1, seq)` mask (int/bool) that is nonzero at image-token positions.
    pub visual_pos_mask: &'a MlxArray,
    /// `(layer_index, features)` pairs; `features` is `(total_image_tokens, hidden)`.
    pub targets: Vec<(usize, UniquePtr<MlxArray>)>,
}

/// Scatter-add `visual_embeds` `(n_img, hidden)` onto `h` `(1, seq, hidden)` at
/// the nonzero positions of `visual_pos_mask` `(1, seq)`, in order. Batch-1 only
/// (VLM prefill is unpadded batch-1). `pub(crate)` for the injection regression
/// test (guards the `slice_update`-is-functional footgun).
pub(crate) fn inject_at_positions(
    h: &MlxArray,
    visual_pos_mask: &MlxArray,
    visual_embeds: &MlxArray,
) -> UniquePtr<MlxArray> {
    let h_shape = mlxcel_core::array_shape(h);
    if h_shape[0] != 1 {
        return mlxcel_core::copy(h);
    }
    let mask_1d = mlxcel_core::slice(visual_pos_mask, &[0, 0], &[1, h_shape[1]]);
    let mask_1d = mlxcel_core::squeeze_axis(&mask_1d, 0);
    let mask_i32 = mlxcel_core::astype(&mask_1d, mlxcel_core::dtype::INT32);
    mlxcel_core::eval(&mask_i32);

    let seq_len = h_shape[1] as usize;
    let mut positions = Vec::new();
    for i in 0..seq_len {
        let val = mlxcel_core::slice(&mask_i32, &[i as i32], &[i as i32 + 1]);
        mlxcel_core::eval(&val);
        if mlxcel_core::item_i32(&val) != 0 {
            positions.push(i as i32);
        }
    }
    if positions.is_empty() {
        return mlxcel_core::copy(h);
    }

    let hidden = h_shape[2];
    let batch_h = mlxcel_core::slice(h, &[0, 0, 0], &[1, h_shape[1], hidden]);
    let batch_h = mlxcel_core::squeeze_axis(&batch_h, 0);

    let idx_arr = mlxcel_core::from_slice_i32(&positions, &[positions.len() as i32]);
    let current = mlxcel_core::take(&batch_h, &idx_arr, 0);
    let n_img = positions.len() as i32;
    let embeds = mlxcel_core::slice(visual_embeds, &[0, 0], &[n_img, hidden]);
    let embeds = mlxcel_core::astype(&embeds, mlxcel_core::array_dtype(&batch_h));
    let updated = mlxcel_core::add(&current, &embeds);

    // `slice_update` is functional (returns a new array); the result MUST be
    // captured or the write is lost. Contiguous image runs (the single-image
    // case) collapse to one slice_update; disjoint runs fall back to per-row.
    let mut result = mlxcel_core::copy(&batch_h);
    let contiguous = positions
        .iter()
        .enumerate()
        .all(|(i, &p)| p == positions[0] + i as i32);
    if contiguous {
        let start = positions[0];
        result =
            mlxcel_core::slice_update(&result, &updated, &[start, 0], &[start + n_img, hidden]);
    } else {
        for (local_idx, &pos) in positions.iter().enumerate() {
            let val = mlxcel_core::slice(
                &updated,
                &[local_idx as i32, 0],
                &[local_idx as i32 + 1, hidden],
            );
            result = mlxcel_core::slice_update(&result, &val, &[pos, 0], &[pos + 1, hidden]);
        }
    }
    mlxcel_core::expand_dims(&result, 0)
}

const GRANITE_MAMBA_SLOTS: [&str; 2] = ["conv_state", "ssm_state"];

pub(crate) const GRANITE_MOE_HYBRID_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec =
    LayerStateSnapshotSpec {
        family: "granitemoehybrid",
        label: "GraniteMoeHybrid",
        encoding: LayerStateEncoding::RecurrentHybrid {
            attention: Some("attn"),
            attention_modes: false,
            rotating: None,
            recurrent: Some("mamba"),
            skip_empty_index: false,
        },
    };

impl LayerStateCodec for GraniteMoeHybridLayerCache {
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String> {
        if matches!(layer, LayerState::Kv(_) | LayerState::Recurrent(_)) {
            Ok(())
        } else {
            Err(format!(
                "GraniteMoeHybrid forward over a {} layer {layer_idx}: expected full or recurrent state",
                layer.storage_name()
            ))
        }
    }

    fn take_from_layer_state(layer: &mut LayerState) -> Self {
        match layer {
            LayerState::Recurrent(state) => GraniteMoeHybridLayerCache::Mamba(Mamba2Cache {
                conv_state: state.take(GRANITE_MAMBA_SLOTS[0]),
                ssm_state: state.take(GRANITE_MAMBA_SLOTS[1]),
            }),
            _ => match std::mem::replace(layer, LayerState::Empty) {
                LayerState::Kv(kv) => GraniteMoeHybridLayerCache::Attention(kv),
                _ => unreachable!("every layer was checked above"),
            },
        }
    }

    fn return_to_layer_state(self, layer: &mut LayerState) {
        match (layer, self) {
            (LayerState::Recurrent(state), GraniteMoeHybridLayerCache::Mamba(mc)) => {
                state.put(GRANITE_MAMBA_SLOTS[0], mc.conv_state);
                state.put(GRANITE_MAMBA_SLOTS[1], mc.ssm_state);
            }
            (layer, GraniteMoeHybridLayerCache::Attention(kv)) => *layer = LayerState::Kv(kv),
            (layer, GraniteMoeHybridLayerCache::Mamba(mc)) => {
                let mut state = RecurrentState::with_slots(&GRANITE_MAMBA_SLOTS);
                state.put(GRANITE_MAMBA_SLOTS[0], mc.conv_state);
                state.put(GRANITE_MAMBA_SLOTS[1], mc.ssm_state);
                *layer = LayerState::Recurrent(state);
            }
        }
    }
}

pub struct GraniteMoeHybridModel {
    config: ModelArgs,
    embed_tokens: UnifiedEmbedding,
    layers: Vec<GraniteMoeHybridDecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    embedding_multiplier: f32,
    logits_scaling: f32,
    eos_token_ids: Vec<i32>,
    fallback: RefCell<Vec<GraniteMoeHybridLayerCache>>,
}

impl GraniteMoeHybridModel {
    fn batch_states_uniform(states: &[Vec<GraniteMoeHybridLayerCache>]) -> bool {
        (0..states[0].len()).all(|idx| {
            let rows: Vec<_> = states
                .iter()
                .filter_map(|row| match &row[idx] {
                    GraniteMoeHybridLayerCache::Mamba(c) => Some(c),
                    _ => None,
                })
                .collect();
            rows.is_empty()
                || (optional_rows_uniform(
                    &rows
                        .iter()
                        .map(|c| c.conv_state.as_deref())
                        .collect::<Vec<_>>(),
                ) && optional_rows_uniform(
                    &rows
                        .iter()
                        .map(|c| c.ssm_state.as_deref())
                        .collect::<Vec<_>>(),
                ))
        })
    }
    fn forward_native_batch(
        &self,
        input_ids: &MlxArray,
        states: &mut [Vec<GraniteMoeHybridLayerCache>],
    ) -> UniquePtr<MlxArray> {
        let batch = states.len();
        let mut h = mlxcel_core::multiply_scalar(
            &self.embed_tokens.forward(input_ids),
            self.embedding_multiplier,
        );
        for (idx, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_layernorm.forward(&h);
            let output = match &layer.mixer {
                Mixer::Mamba(mixer) => {
                    let rows: Vec<_> = states
                        .iter()
                        .map(|row| match &row[idx] {
                            GraniteMoeHybridLayerCache::Mamba(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    let mut stacked = stack_mamba2(&rows).expect("uniform recurrent states");
                    let output = mixer.forward(&normed, Some(&mut stacked));
                    for (row, state) in states.iter_mut().zip(split_mamba2(&stacked, batch)) {
                        row[idx] = GraniteMoeHybridLayerCache::Mamba(state);
                    }
                    output
                }
                Mixer::Attention(attn) => {
                    let mut caches: Vec<_> = states
                        .iter_mut()
                        .map(|row| match &mut row[idx] {
                            GraniteMoeHybridLayerCache::Attention(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    attn.forward_batched_decode(&normed, &mut caches)
                }
            };
            h = mlxcel_core::add(
                &h,
                &mlxcel_core::multiply_scalar(&output, layer.residual_multiplier),
            );
            let normed = layer.post_attention_layernorm.forward(&h);
            let output = layer.feed_forward.forward(&normed);
            h = mlxcel_core::add(
                &h,
                &mlxcel_core::multiply_scalar(&output, layer.residual_multiplier),
            );
        }
        let h = self.norm.forward(&h);
        let logits = if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };
        mlxcel_core::divide_scalar(&logits, self.logits_scaling)
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    pub fn make_caches(&self) -> Vec<GraniteMoeHybridLayerCache> {
        self.layers.iter().map(|l| l.make_cache()).collect()
    }

    fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [GraniteMoeHybridLayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(inputs, caches, None)
    }

    /// [`Self::forward_with_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070).
    fn forward_rows_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [GraniteMoeHybridLayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // h = embed_tokens(x) * embedding_multiplier.
        let h = self.embed_tokens.forward(inputs);
        let h = mlxcel_core::multiply_scalar(&h, self.embedding_multiplier);
        self.run_from_embedded(h, caches, None, row)
    }

    /// Raw token-embedding lookup, no `embedding_multiplier`. Used by the
    /// Granite 4 Vision wrapper, which zeroes image slots then relies on
    /// multi-depth injection ([`HybridInjection`]) for image content.
    pub fn input_embeddings(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// Forward from a pre-computed (un-scaled) embedding stream, applying
    /// `embedding_multiplier` here, with optional multi-depth visual injection
    /// (Granite 4 Vision). Routes through the model's own sequence state so
    /// recurrent conv/SSM state and KV offsets advance exactly once.
    pub(crate) fn forward_embeds_with_injection(
        &self,
        inputs_embeds: &MlxArray,
        injection: Option<&HybridInjection>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_embeds_rows_with_injection(inputs_embeds, injection, seq_id, None)
    }

    /// [`Self::forward_embeds_with_injection`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, #3070).
    ///
    /// Used by: `LanguageModel::last_row_logits` here and in
    /// `Granite4VisionVLModel`
    pub(crate) fn forward_embeds_rows_with_injection(
        &self,
        inputs_embeds: &MlxArray,
        injection: Option<&HybridInjection>,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("GraniteMoeHybrid", id);
        }
        let h = mlxcel_core::multiply_scalar(inputs_embeds, self.embedding_multiplier);
        let mut fallback = self.fallback.borrow_mut();
        self.run_from_embedded(h, &mut fallback, injection, row)
    }

    pub(crate) fn forward_embeds_layer_state(
        &self,
        inputs_embeds: &MlxArray,
        injection: Option<&HybridInjection>,
        state: &mut [LayerState],
        row: Option<usize>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let mut caches = LentStates::<GraniteMoeHybridLayerCache>::take(state)?;
        let h = mlxcel_core::multiply_scalar(inputs_embeds, self.embedding_multiplier);
        Ok(self.run_from_embedded(h, &mut caches, injection, row))
    }

    /// Run the decoder stack + norm + head from an already-`embedding_multiplier`
    /// scaled hidden state. Injects visual features at masked positions *before*
    /// each targeted layer when `injection` is present. `row` selects the
    /// positions the final norm and head project: all of them for `None`, one
    /// for `Some` (every layer still runs over all rows, so the recurrent and
    /// KV state advance as in the full forward; `logits_scaling` then divides
    /// that row only).
    fn run_from_embedded(
        &self,
        mut h: UniquePtr<MlxArray>,
        caches: &mut [GraniteMoeHybridLayerCache],
        injection: Option<&HybridInjection>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Single causal mask anchored on the first attention layer's offset.
        // Mamba layers stay causal via conv left-padding + the SSD `tril`, so
        // they need no mask on the single-sequence path.
        let attn_offset = caches
            .iter()
            .find(|c| matches!(c, GraniteMoeHybridLayerCache::Attention(_)))
            .map(|c| c.offset())
            .unwrap_or(0);
        // A single row leaves causality to MLX's causal mode where MLX
        // fuses it (#3051).
        let attention = PrefillAttention::new(
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
            self.config.head_dim(),
        );
        let attn_mask = prefill_causal_mask(
            seq_len,
            attn_offset,
            shape[0],
            attention,
            mlxcel_core::array_dtype(&h),
        );

        for (idx, (layer, cache)) in self.layers.iter().zip(caches.iter_mut()).enumerate() {
            // Multi-depth visual injection happens before the targeted layer
            // (layer 0 injection lands right after the embedding scale).
            if let Some(inj) = injection {
                for (target_layer, feats) in inj.targets.iter() {
                    if *target_layer == idx {
                        h = inject_at_positions(&h, inj.visual_pos_mask, feats);
                    }
                }
            }
            let mask = if layer.is_attention() {
                attn_mask.as_deref()
            } else {
                None
            };
            h = layer.forward(&h, cache, mask);
        }

        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        // Tied embeddings unless an explicit lm_head exists, then logits /
        // logits_scaling (applies to both heads, matching the reference).
        let logits = if let Some(ref head) = self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };
        mlxcel_core::divide_scalar(&logits, self.logits_scaling)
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

    /// Build from owned weights. Applies the Granite sanitize internally so every
    /// load path (directory loader and the owned-weights route) produces the same
    /// canonical layout.
    pub fn from_weights(args: ModelArgs, weights: WeightMap) -> Result<Self, String> {
        let weights = sanitize_weights(weights, &args);

        let gs = args.group_size();
        let bits = args.bits();
        let eps = args.rms_norm_eps;

        let embed_tokens =
            UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", gs, bits)?;

        let intermediate = args.mamba_intermediate();
        let conv_dim = args.conv_dim();
        let attn_head_dim = args.head_dim() as i32;
        let rope_base = if args.use_rope() {
            Some(args.rope_theta)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{i}");

            let mixer = if args.is_mamba_layer(i) {
                let mamba_prefix = format!("{prefix}.mamba");
                let conv_weight =
                    get_weight_copy(&weights, &format!("{mamba_prefix}.conv1d.weight"))?;
                let conv_bias = weights
                    .get(&format!("{mamba_prefix}.conv1d.bias"))
                    .map(|w| mlxcel_core::copy(w));
                let in_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mamba_prefix}.in_proj"),
                    gs,
                    bits,
                )?;
                let out_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{mamba_prefix}.out_proj"),
                    gs,
                    bits,
                )?;
                let norm = GraniteMoeHybridRMSNormGated {
                    weight: get_weight_copy(&weights, &format!("{mamba_prefix}.norm.weight"))?,
                    eps,
                    dim: intermediate as i32,
                };

                Mixer::Mamba(GraniteMoeHybridMamba2Mixer {
                    num_heads: args.mamba_n_heads,
                    ssm_state_size: args.mamba_d_state,
                    conv_kernel_size: args.mamba_d_conv,
                    intermediate_size: intermediate,
                    n_groups: args.mamba_n_groups,
                    head_dim: args.mamba_d_head,
                    time_step_limit: args.time_step_limit,
                    conv_dim,
                    conv_weight,
                    conv_bias,
                    in_proj,
                    dt_bias: get_weight_copy(&weights, &format!("{mamba_prefix}.dt_bias"))?,
                    a_log: get_weight_copy(&weights, &format!("{mamba_prefix}.A_log"))?,
                    d_param: get_weight_copy(&weights, &format!("{mamba_prefix}.D"))?,
                    norm,
                    out_proj,
                })
            } else {
                let attn_prefix = format!("{prefix}.self_attn");
                Mixer::Attention(GraniteMoeHybridAttention {
                    q_proj: UnifiedLinear::from_weights(
                        &weights,
                        &format!("{attn_prefix}.q_proj"),
                        gs,
                        bits,
                    )?,
                    k_proj: UnifiedLinear::from_weights(
                        &weights,
                        &format!("{attn_prefix}.k_proj"),
                        gs,
                        bits,
                    )?,
                    v_proj: UnifiedLinear::from_weights(
                        &weights,
                        &format!("{attn_prefix}.v_proj"),
                        gs,
                        bits,
                    )?,
                    o_proj: UnifiedLinear::from_weights(
                        &weights,
                        &format!("{attn_prefix}.o_proj"),
                        gs,
                        bits,
                    )?,
                    num_heads: args.num_attention_heads as i32,
                    num_kv_heads: args.num_key_value_heads as i32,
                    head_dim: attn_head_dim,
                    // Granite uses `attention_multiplier` as the SDPA scale.
                    scale: args.attention_multiplier,
                    rope_base,
                })
            };

            let feed_forward = build_feed_forward(&weights, &args, &prefix)?;

            let input_layernorm = RMSNorm::new(
                get_weight_copy(&weights, &format!("{prefix}.input_layernorm.weight"))?,
                eps,
            );
            let post_attention_layernorm = RMSNorm::new(
                get_weight_copy(
                    &weights,
                    &format!("{prefix}.post_attention_layernorm.weight"),
                )?,
                eps,
            );

            layers.push(GraniteMoeHybridDecoderLayer {
                mixer,
                feed_forward,
                input_layernorm,
                post_attention_layernorm,
                residual_multiplier: args.residual_multiplier,
            });
        }

        let norm = RMSNorm::new(get_weight_copy(&weights, "model.norm.weight")?, eps);

        let lm_head = if !args.tie_word_embeddings && weights.contains_key("lm_head.weight") {
            Some(UnifiedLinear::from_weights(&weights, "lm_head", gs, bits)?)
        } else {
            None
        };

        let internal_caches: Vec<GraniteMoeHybridLayerCache> =
            layers.iter().map(|l| l.make_cache()).collect();
        let embedding_multiplier = args.embedding_multiplier;
        let logits_scaling = args.logits_scaling;
        let eos_token_ids = args.eos_token_ids();

        Ok(Self {
            config: args,
            embed_tokens,
            layers,
            norm,
            lm_head,
            embedding_multiplier,
            logits_scaling,
            eos_token_ids,
            fallback: RefCell::new(internal_caches),
        })
    }
}

/// Build the per-layer feed-forward: dense `mlp`, or `block_sparse_moe` +
/// `shared_mlp` when `use_moe`.
pub(crate) fn build_feed_forward(
    weights: &WeightMap,
    args: &ModelArgs,
    prefix: &str,
) -> Result<FeedForward, String> {
    let gs = args.group_size();
    let bits = args.bits();

    if args.use_moe() {
        let moe = GraniteMoeHybridMoE {
            router: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.block_sparse_moe.router.layer"),
                gs,
                bits,
            )?,
            switch_mlp: SwitchGLU::from_weights(
                weights,
                &format!("{prefix}.block_sparse_moe.switch_mlp"),
                gs,
                bits,
            )?,
            top_k: args.num_experts_per_tok as i32,
            num_experts: args.num_local_experts as i32,
        };
        let shared = GraniteMoeHybridSharedMLP {
            input_linear: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.shared_mlp.input_linear"),
                gs,
                bits,
            )?,
            output_linear: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.shared_mlp.output_linear"),
                gs,
                bits,
            )?,
            shared_intermediate: args.shared_intermediate_size as i32,
        };
        Ok(FeedForward::Moe { moe, shared })
    } else if weights.contains_key(&format!("{prefix}.shared_mlp.input_linear.weight"))
        && !weights.contains_key(&format!("{prefix}.mlp.gate_proj.weight"))
    {
        // Dense checkpoint whose fused `shared_mlp.input_linear` was left intact
        // by sanitize (quantized: the fused weight cannot be split). Use it as-is.
        Ok(FeedForward::DenseShared(GraniteMoeHybridSharedMLP {
            input_linear: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.shared_mlp.input_linear"),
                gs,
                bits,
            )?,
            output_linear: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.shared_mlp.output_linear"),
                gs,
                bits,
            )?,
            shared_intermediate: args.shared_intermediate_size as i32,
        }))
    } else {
        let mlp_prefix = format!("{prefix}.mlp");
        Ok(FeedForward::Dense(GraniteMoeHybridMLP {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{mlp_prefix}.gate_proj"),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{mlp_prefix}.up_proj"),
                gs,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{mlp_prefix}.down_proj"),
                gs,
                bits,
            )?,
        }))
    }
}

// Weight sanitize (mirrors the reference `sanitize`).
//
// 1. Depthwise conv weight orientation: PyTorch stores `[conv_dim, 1, d_conv]`;
//    MLX/mlxcel wants `[conv_dim, d_conv, 1]`. The mlx-community checkpoints are
//    already MLX-layout (`shape[-1] == 1`), so this is a no-op there but keeps
//    raw HF exports loadable.
// 2. MoE: split `block_sparse_moe.input_linear` `[E, 2*ffn, hidden]` into
//    `switch_mlp.gate_proj` / `up_proj` (along axis 1) and rename `output_linear`
//    -> `switch_mlp.down_proj`. The mlx-community 4-bit MoE checkpoint may already
//    ship the stacked `switch_mlp.*`, so this probes and skips when present.
//    Quantized `input_linear` is never sliced (slicing a quantized tensor is
//    unsound); a pre-stacked checkpoint is required for quantized MoE.
// 3. Dense: rename `shared_mlp.input_linear` -> `mlp.gate_proj`/`up_proj` (split)
//    and `shared_mlp.output_linear` -> `mlp.down_proj`. The mlx-community dense
//    checkpoint already ships `mlp.*` (the converter ran this), so it is a no-op;
//    it only fires for a raw, non-quantized HF export.
pub(super) fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> WeightMap {
    // 1. Conv weight orientation.
    let conv_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("conv1d.weight"))
        .cloned()
        .collect();
    for k in conv_keys {
        if let Some(v) = weights.get(&k) {
            let shape = mlxcel_core::array_shape(v);
            if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                let transposed = mlxcel_core::swap_axes(v, -1, -2);
                weights.insert(k, transposed);
            }
        }
    }

    if args.use_moe() {
        // 2. MoE input_linear split -> switch_mlp gate/up; output_linear -> down.
        for l in 0..args.num_hidden_layers {
            let moe_prefix = format!("model.layers.{l}.block_sparse_moe");
            // Already stacked (mlx-community layout): nothing to do.
            if weights.contains_key(&format!("{moe_prefix}.switch_mlp.gate_proj.weight")) {
                continue;
            }
            let input_key = format!("{moe_prefix}.input_linear.weight");
            // Only split a present, non-quantized input_linear (slicing a
            // quantized tensor is unsound; pre-stacked is required for quant MoE).
            if weights.contains_key(&input_key)
                && !weights.contains_key(&format!("{moe_prefix}.input_linear.scales"))
                && let Some(input_weight) = weights.remove(&input_key)
            {
                // input_linear is [E, 2*expert_hidden, hidden]; split dim 1 in half.
                let shape = mlxcel_core::array_shape(&input_weight);
                let half = shape[1] / 2;
                // Each half is packed into its own buffer here, once. As a
                // slice it would be a view whose expert stride is
                // `2F * H` rather than `F * H`; the CUDA grouped `gather_mm`
                // arms then repack it on every prefill and batched-decode
                // call (lablup/mlxcel#3760). Materialized per layer so the
                // fused buffer is released as we go.
                let gate = mlxcel_core::contiguous(&slice_axis(&input_weight, 1, 0, half), false);
                let up =
                    mlxcel_core::contiguous(&slice_axis(&input_weight, 1, half, shape[1]), false);
                let ptrs: Vec<*const MlxArray> = [&gate, &up]
                    .into_iter()
                    .map(|a| a.as_ref().unwrap() as *const MlxArray)
                    .collect();
                // SAFETY: both pointers borrow arrays that live until the
                // inserts below.
                unsafe { mlxcel_core::eval_all(&ptrs) };
                weights.insert(format!("{moe_prefix}.switch_mlp.gate_proj.weight"), gate);
                weights.insert(format!("{moe_prefix}.switch_mlp.up_proj.weight"), up);
            }
            if let Some(out) = weights.remove(&format!("{moe_prefix}.output_linear.weight")) {
                weights.insert(format!("{moe_prefix}.switch_mlp.down_proj.weight"), out);
            }
        }
    } else {
        // 3. Dense shared_mlp.input_linear -> mlp.gate/up; output_linear -> down.
        for l in 0..args.num_hidden_layers {
            let layer_prefix = format!("model.layers.{l}");
            // Already converted (mlx-community layout): nothing to do.
            if weights.contains_key(&format!("{layer_prefix}.mlp.gate_proj.weight")) {
                continue;
            }
            // Quantized fused `input_linear` cannot be split (slicing a quantized
            // tensor is unsound); leave the whole fused `shared_mlp` intact so
            // `build_feed_forward` loads it via `FeedForward::DenseShared`.
            if weights.contains_key(&format!("{layer_prefix}.shared_mlp.input_linear.scales")) {
                continue;
            }
            let input_key = format!("{layer_prefix}.shared_mlp.input_linear.weight");
            if weights.contains_key(&input_key)
                && let Some(input_weight) = weights.remove(&input_key)
            {
                let shape = mlxcel_core::array_shape(&input_weight);
                let half = shape[0] / 2;
                let gate = slice_axis(&input_weight, 0, 0, half);
                let up = slice_axis(&input_weight, 0, half, 2 * half);
                weights.insert(format!("{layer_prefix}.mlp.gate_proj.weight"), gate);
                weights.insert(format!("{layer_prefix}.mlp.up_proj.weight"), up);
            }
            if let Some(out) =
                weights.remove(&format!("{layer_prefix}.shared_mlp.output_linear.weight"))
            {
                weights.insert(format!("{layer_prefix}.mlp.down_proj.weight"), out);
            }
        }
    }

    weights
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for GraniteMoeHybridModel {
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| match &layer.mixer {
                    Mixer::Attention(_) => LayerStateKind::Full,
                    Mixer::Mamba(_) => LayerStateKind::Recurrent,
                })
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            self.layers
                .iter()
                .map(|layer| match &layer.mixer {
                    Mixer::Attention(_) => LayerState::Kv(KVCache::new()),
                    Mixer::Mamba(_) => {
                        LayerState::Recurrent(RecurrentState::with_slots(&GRANITE_MAMBA_SLOTS))
                    }
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(GRANITE_MOE_HYBRID_LAYER_STATE_SNAPSHOT)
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
        check_forward_rows("GraniteMoeHybrid", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            if let Some(embeds) = request.input_embeddings {
                return self.forward_embeds_layer_state(embeds, None, state, request.last_pos);
            }
            let mut caches = LentStates::<GraniteMoeHybridLayerCache>::take(state)?;
            return Ok(self.forward_rows_with_caches(
                request.input_ids,
                &mut caches,
                request.last_pos,
            ));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "GraniteMoeHybrid forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentStates<'_, GraniteMoeHybridLayerCache>> = rows
            .iter_mut()
            .map(|state| LentStates::<GraniteMoeHybridLayerCache>::take(state))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<GraniteMoeHybridLayerCache>> =
            lent.iter_mut().map(LentStates::take_vec).collect();
        let logits =
            if shape[1] != 1 || request.mask.is_some() || !Self::batch_states_uniform(&typed) {
                let outputs: Vec<_> = typed
                    .iter_mut()
                    .enumerate()
                    .map(|(row, state)| {
                        let input = mlxcel_core::slice(
                            request.input_ids,
                            &[row as i32, 0],
                            &[row as i32 + 1, shape[1]],
                        );
                        self.forward_with_caches(&input, state)
                    })
                    .collect();
                mlxcel_core::concatenate_many(&outputs.iter().map(|v| &**v).collect::<Vec<_>>(), 0)
            } else {
                self.forward_native_batch(request.input_ids, &mut typed)
            };
        for (row, caches) in lent.iter_mut().zip(typed) {
            row.replace(caches);
        }
        Ok(logits)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = crate::models::ssm_layer_state::check_legacy_batched_with_ids(
            "GraniteMoeHybrid",
            input_ids,
            seq_ids,
            batch_caches.len(),
        );
        if batch_caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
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
        *self.fallback.borrow_mut() = GraniteMoeHybridModel::make_caches(self);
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
                Some(Mixer::Attention(_)) => LayerStateKind::Full,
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
        false // Padding tokens corrupt the Mamba2 conv/ssm recurrent state.
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = GraniteMoeHybridModel::make_caches(self);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("GraniteMoeHybrid", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match input_embeddings {
            Some(embeds) => self.forward_embeds_with_injection(embeds, None, None),
            None => {
                let mut fallback = self.fallback.borrow_mut();
                self.forward_with_caches(input_ids, &mut fallback)
            }
        }
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("GraniteMoeHybrid", id);
        }
        match input_embeddings {
            Some(embeds) => self.forward_embeds_with_injection(embeds, None, None),
            None => {
                let mut fallback = self.fallback.borrow_mut();
                self.forward_with_caches(input_ids, &mut fallback)
            }
        }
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
            refuse_sequence_id("GraniteMoeHybrid", id);
        }
        Some(match input_embeddings {
            Some(embeds) => {
                self.forward_embeds_rows_with_injection(embeds, None, None, Some(last_pos))
            }
            None => {
                let mut fallback = self.fallback.borrow_mut();
                self.forward_rows_with_caches(input_ids, &mut fallback, Some(last_pos))
            }
        })
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.input_embeddings(input_ids))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }
}
