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

// Jamba: Hybrid Mamba + Transformer architecture for mlxcel-core
// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/jamba.py
//
// Key features:
// - Interleaved Mamba and Attention blocks (configurable pattern)
// - Optional Sparse MoE through the shared `switch_layers::SwitchGLU`
//   (quantized experts via gather_qmm, dense via gather_mm)
// - Mamba blocks with dt/b/c layernorms
// - Mixed cache: KVCache for attention, MambaCache for Mamba

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::{
    BatchedAttentionMetadata, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{
    FusedQKVLinear, KVCache, Linear, RMSNorm, UnifiedEmbedding, UnifiedLinear,
};
use mlxcel_core::utils::{silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use super::recurrent_batch::{optional_rows_uniform, split_rows, stack_optional_rows};
use super::recurrent_snapshot::{push_optional, restore_optional};
use super::ssm_a::ssm_a_from_log;
use super::ssm_layer_state::{LayerStateCodec, LentStates, check_forward_rows, refuse_sequence_id};
use super::switch_layers::{SwitchGLU, moe_weighted_sum, stack_experts_in_range};

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    /// Declared quantization mode. Absent means `"affine"`, which is what every
    /// published Jamba conversion declares. Read so the loader can refuse a mode
    /// it would otherwise silently reinterpret; see [`JambaConfig::quantization_mode`].
    #[serde(default = "default_quantization_mode")]
    pub mode: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JambaConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    // Attention layer pattern
    #[serde(default)]
    pub attn_layer_offset: usize,
    #[serde(default = "default_attn_layer_period")]
    pub attn_layer_period: usize,

    // Expert (MoE) layer pattern
    #[serde(default)]
    pub expert_layer_offset: usize,
    #[serde(default = "default_expert_layer_period")]
    pub expert_layer_period: usize,

    // Mamba parameters
    #[serde(default = "default_mamba_d_conv")]
    pub mamba_d_conv: usize,
    #[serde(default = "default_mamba_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_mamba_expand")]
    pub mamba_expand: usize,
    #[serde(default, deserialize_with = "deserialize_mamba_dt_rank")]
    pub mamba_dt_rank: usize,
    #[serde(default)]
    pub mamba_proj_bias: bool,
    #[serde(default = "default_true")]
    pub mamba_conv_bias: bool,

    // MoE parameters
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub layers_block_type: Option<Vec<String>>,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

impl JambaConfig {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// The declared quantization mode, defaulting to `"affine"` when the
    /// `quantization` block is absent or does not name one.
    pub fn quantization_mode(&self) -> &str {
        self.quantization
            .as_ref()
            .map(|q| q.mode.as_str())
            .unwrap_or("affine")
    }
}

fn default_quantization_mode() -> String {
    "affine".to_string()
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_attn_layer_period() -> usize {
    8
}

fn default_expert_layer_period() -> usize {
    2
}

fn default_mamba_d_conv() -> usize {
    4
}

fn default_mamba_d_state() -> usize {
    16
}

fn default_mamba_expand() -> usize {
    2
}

fn default_num_experts() -> usize {
    1
}

fn default_num_experts_per_tok() -> usize {
    1
}

fn default_true() -> bool {
    true
}

fn deserialize_mamba_dt_rank<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum DtRank {
        Number(usize),
        String(String),
    }

    match DtRank::deserialize(deserializer)? {
        DtRank::Number(n) => Ok(n),
        DtRank::String(s) if s == "auto" => Ok(0), // Will be computed in post_init
        DtRank::String(s) => Err(D::Error::custom(format!("invalid mamba_dt_rank: {}", s))),
    }
}

impl JambaConfig {
    pub fn post_init(&mut self) {
        // Compute dt_rank if "auto"
        if self.mamba_dt_rank == 0 {
            self.mamba_dt_rank = self.hidden_size.div_ceil(16);
        }

        // Generate layers_block_type if not provided
        if self.layers_block_type.is_none() {
            let block_types: Vec<String> = (0..self.num_hidden_layers)
                .map(|i| {
                    if i % self.attn_layer_period == self.attn_layer_offset {
                        "attention".to_string()
                    } else {
                        "mamba".to_string()
                    }
                })
                .collect();
            self.layers_block_type = Some(block_types);
        }
    }

    pub fn get_layers_block_type(&self) -> Vec<String> {
        self.layers_block_type.clone().unwrap_or_else(|| {
            (0..self.num_hidden_layers)
                .map(|i| {
                    if i % self.attn_layer_period == self.attn_layer_offset {
                        "attention".to_string()
                    } else {
                        "mamba".to_string()
                    }
                })
                .collect()
        })
    }

    pub fn get_head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn get_mamba_intermediate_size(&self) -> usize {
        self.mamba_expand * self.hidden_size
    }

    pub fn is_expert_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 1
            && (layer_idx + self.expert_layer_offset).is_multiple_of(self.expert_layer_period)
    }
}

// Jamba Cache Types.
/// Cache for Mamba blocks (conv state + SSM state)
pub struct JambaMambaCache {
    pub conv_state: Option<UniquePtr<MlxArray>>,
    pub ssm_state: Option<UniquePtr<MlxArray>>,
}

impl JambaMambaCache {
    pub fn new() -> Self {
        Self {
            conv_state: None,
            ssm_state: None,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        push_optional(snapshot, format!("{prefix}.conv_state"), &self.conv_state);
        push_optional(snapshot, format!("{prefix}.ssm_state"), &self.ssm_state);
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        self.conv_state = restore_optional(snapshot, format!("{prefix}.conv_state"));
        self.ssm_state = restore_optional(snapshot, format!("{prefix}.ssm_state"));
    }
}

impl Default for JambaMambaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Enum for mixed cache types
pub enum JambaLayerCache {
    Attention(KVCache),
    Mamba(JambaMambaCache),
}

impl JambaLayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            JambaLayerCache::Attention(kv) => kv.offset,
            JambaLayerCache::Mamba(_) => 0,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            JambaLayerCache::Attention(kv) => {
                push_optional(snapshot, format!("{prefix}.attention.keys"), &kv.keys);
                push_optional(snapshot, format!("{prefix}.attention.values"), &kv.values);
            }
            JambaLayerCache::Mamba(cache) => {
                cache.snapshot_into(snapshot, &format!("{prefix}.mamba"))
            }
        }
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            JambaLayerCache::Attention(kv) => {
                kv.keys = restore_optional(snapshot, format!("{prefix}.attention.keys"));
                kv.values = restore_optional(snapshot, format!("{prefix}.attention.values"));
                kv.offset = snapshot.token_len() as i32;
            }
            JambaLayerCache::Mamba(cache) => {
                cache.restore_from(snapshot, &format!("{prefix}.mamba"));
            }
        }
    }
}

// MLP (Non-MoE Feed Forward).
struct JambaMLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl JambaMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(result) = mlxcel_core::layers::compiled_swiglu_mlp(
            x,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ) {
            return result;
        }

        let gate = silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        let gated = mlxcel_core::multiply(&gate, &up);
        self.down_proj.forward(&gated)
    }
}

// Sparse MoE Block.
struct JambaSparseMoeBlock {
    /// Loaded through `UnifiedLinear` rather than the plain `load_linear`
    /// because real quantized Jamba MoE conversions ship the router packed with
    /// its own `.scales` / `.biases`, at a width that need not match the
    /// top-level one (`ncls-p/AI21-Jamba2-Mini-mlx-4Bit` declares 8-bit routers
    /// under a 4-bit default). `UnifiedLinear` infers the per-tensor width from
    /// the packed-weight and scales shapes, so both widths load correctly.
    router: UnifiedLinear,
    switch_mlp: SwitchGLU,
    num_experts_per_tok: usize,
}

impl JambaSparseMoeBlock {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // The shared `SwitchGLU` takes a 2D `[tokens, hidden]` activation and a
        // 2D `[tokens, top_k]` index plane (it does its own `expand_dims` before
        // the gather), so flatten the leading dims here and restore them at the
        // end. The family-local `SwitchGLU` this replaced passed a 3D `x`
        // straight through and then expanded it twice, which made every routed
        // token abort in `reshape` before it ever reached an expert (#974).
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden = orig_shape[orig_shape.len() - 1];
        let x_flat = if orig_shape.len() > 2 {
            let tokens: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[tokens, hidden])
        } else {
            mlxcel_core::copy(x)
        };

        let gates = self.router.forward(&x_flat);
        let k = self.num_experts_per_tok as i32;

        // Top-k expert selection: argpartition over the negated logits puts the
        // k largest first, so the head slice is the top-k set.
        let neg_gates = mlxcel_core::negative(&gates);
        let inds = mlxcel_core::argpartition(&neg_gates, k - 1, -1);
        let inds = slice_axis(&inds, -1, 0, k);

        // Get scores for selected experts
        let scores = mlxcel_core::take_along_axis(&gates, &inds, -1);
        let scores = mlxcel_core::softmax(&scores, -1);

        // [tokens, top_k, hidden]
        let expert_out = self.switch_mlp.forward(&x_flat, &inds);
        let combined = moe_weighted_sum(&expert_out, &scores, mlxcel_core::array_dtype(&x_flat));

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&combined, &orig_shape)
        } else {
            combined
        }
    }
}

// Feed Forward Enum.
enum FeedForward {
    MLP(JambaMLP),
    MoE(JambaSparseMoeBlock),
}

impl FeedForward {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            FeedForward::MLP(mlp) => mlp.forward(x),
            FeedForward::MoE(moe) => moe.forward(x),
        }
    }
}

// Jamba Attention.
struct JambaAttention {
    qkv_proj: FusedQKVLinear,
    o_proj: UnifiedLinear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl SplitAttention for JambaAttention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.n_heads as i32,
            num_kv_heads: self.n_kv_heads as i32,
            head_dim: self.head_dim as i32,
            scale: self.scale,
        }
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        _offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (mlxcel_core::copy(q), mlxcel_core::copy(k))
    }
}

impl JambaAttention {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let (q, k, v) = self.qkv_proj.forward(x);
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, 1, 0)
            .expect("valid Jamba batched attention metadata");
        self.o_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
    }

    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: Option<&mut KVCache>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let batch = shape[0];
        let seq_len = shape[1];

        let (queries, keys, values) = self.qkv_proj.forward(x);

        // Reshape to [batch, seq, n_heads, head_dim]
        let queries = mlxcel_core::reshape(
            &queries,
            &[batch, seq_len, self.n_heads as i32, self.head_dim as i32],
        );
        let keys = mlxcel_core::reshape(
            &keys,
            &[batch, seq_len, self.n_kv_heads as i32, self.head_dim as i32],
        );
        let values = mlxcel_core::reshape(
            &values,
            &[batch, seq_len, self.n_kv_heads as i32, self.head_dim as i32],
        );

        // Transpose to [batch, n_heads, seq, head_dim]
        let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
        let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
        let values = mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]);

        // Update cache
        let (keys, values) = if let Some(c) = cache {
            c.update_and_fetch(keys, values)
        } else {
            (keys, values)
        };

        // A multi-token forward with no mask is a causal prefill; the
        // unmasked `attention_from_ptr` path is not causal, so take MLX's
        // maskless causal SDPA mode explicitly.
        let output = if mask.is_none() && seq_len > 1 {
            mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        // Transpose back and reshape
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, seq_len, -1]);

        self.o_proj.forward(&output)
    }
}

// Timesteps walked by the per-step graph scan on this thread (tests only).
// Issue #1981: on a backend with a fused-scan port the prefill must not take
// that loop, which issues several small ops per timestep per Mamba layer.
#[cfg(test)]
thread_local! {
    pub(super) static GRAPH_SCAN_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    // Makes the mixer take the graph scan even where the fused kernel would
    // accept the inputs, so the fallback is testable on every backend (#3073).
    pub(super) static FORCE_GRAPH_SCAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn graph_scan_forced() -> bool {
    FORCE_GRAPH_SCAN.with(|f| f.get())
}

#[cfg(not(test))]
#[inline(always)]
fn graph_scan_forced() -> bool {
    false
}

/// Timesteps of the Mamba1 graph scan whose `[B, T, D, N]` state increments
/// and decays are built at once. Building them for the whole prefill piece
/// cost two `[B, L, D, N]` tensors (one of them a float32 `exp`) before the
/// sequential loop; per block they stay bounded by this length (#3073).
pub(super) const GRAPH_SCAN_BLOCK: i32 = 256;

/// `exp(delta * A)` in the activation dtype of `x`. `A` is float32 only for
/// f16 activations (see `JambaMambaMixer::scan_a`); the decay lies in (0, 1],
/// so rounding it back keeps the state, and everything after it, in the
/// activation dtype, as `MambaBlock::ssm_step` does.
fn decay_in_activation_dtype(delta_a: &MlxArray, x: &MlxArray) -> UniquePtr<MlxArray> {
    let decay = mlxcel_core::exp(delta_a);
    let dtype = mlxcel_core::array_dtype(x);
    if mlxcel_core::array_dtype(&decay) == dtype {
        decay
    } else {
        mlxcel_core::astype(&decay, dtype)
    }
}

/// Mamba1 selective scan as a graph, the fallback when the fused kernel does
/// not accept the inputs (mixed dtypes on CUDA, the CPU,
/// `MLXCEL_MAMBA1_SCAN_KERNEL=0`).
///
/// `x` and `delta` are `[B, L, D]`, `b` and `c` `[B, L, N]`, `a` `[D, N]`,
/// `d` `[D]`. Walks the timesteps in order, building the per-step state
/// increment `(delta * x) B` and decay `exp(delta A)` one block of `block`
/// steps at a time. Each step reads its output row `y_t = state_t @ C_t`
/// right away and the rows are stacked once at the end; materializing every
/// `[B, D, N]` state and concatenating it one step at a time (as this used
/// to) re-copied the growing tensor on every step, which made prefill
/// quadratic in the prompt length. The arithmetic is elementwise per step, so
/// the block length does not change the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn graph_selective_scan(
    x: &MlxArray,
    delta: &MlxArray,
    b: &MlxArray,
    c: &MlxArray,
    a: &MlxArray,
    d: &MlxArray,
    state: Option<&MlxArray>,
    block: i32,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    assert!(block > 0, "graph scan block must be greater than zero");
    let shape = mlxcel_core::array_shape(x);
    let (batch, seq_len, d_inner) = (shape[0], shape[1], shape[2]);
    let state_size = mlxcel_core::array_shape(b)[2];

    let mut current_state = state.map(mlxcel_core::copy);
    let mut y_steps: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(seq_len as usize);

    for block_start in (0..seq_len).step_by(block as usize) {
        let block_end = (block_start + block).min(seq_len);
        let block_len = block_end - block_start;
        let x_blk = slice_axis(x, 1, block_start, block_end);
        let delta_blk = slice_axis(delta, 1, block_start, block_end);
        let b_blk = slice_axis(b, 1, block_start, block_end);

        // new_state = (delta * x)[..., None] * B[..., None, :]
        let delta_x = mlxcel_core::multiply(&delta_blk, &x_blk);
        let delta_x_exp = mlxcel_core::reshape(&delta_x, &[batch, block_len, d_inner, 1]);
        let b_exp = mlxcel_core::reshape(&b_blk, &[batch, block_len, 1, state_size]);
        let new_state = mlxcel_core::multiply(&delta_x_exp, &b_exp);

        // dtA = exp(delta[..., None] * A)
        let delta_exp = mlxcel_core::reshape(&delta_blk, &[batch, block_len, d_inner, 1]);
        let dt_a = decay_in_activation_dtype(&mlxcel_core::multiply(&delta_exp, a), x);

        for i in 0..block_len {
            let new_state_t = mlxcel_core::squeeze_axis(&slice_axis(&new_state, 1, i, i + 1), 1);
            let updated_t = if let Some(ref prev) = current_state {
                // new_state[:, t] = state * dtA[:, t] + new_state[:, t]
                let dt_a_t = mlxcel_core::squeeze_axis(&slice_axis(&dt_a, 1, i, i + 1), 1);
                let prev_contrib = mlxcel_core::multiply(prev, &dt_a_t);
                mlxcel_core::add(&prev_contrib, &new_state_t)
            } else {
                new_state_t
            };

            let t = block_start + i;
            let c_t = mlxcel_core::squeeze_axis(&slice_axis(c, 1, t, t + 1), 1);
            let c_exp = mlxcel_core::reshape(&c_t, &[batch, state_size, 1]);
            y_steps.push(mlxcel_core::squeeze_axis(
                &mlxcel_core::matmul(&updated_t, &c_exp),
                -1,
            ));
            current_state = Some(updated_t);
        }
    }

    let y_ptrs: Vec<*const MlxArray> = y_steps
        .iter()
        .map(|arr| arr.as_ref().unwrap() as *const MlxArray)
        .collect();
    let y = mlxcel_core::stack(&y_ptrs, 1);

    // y = y + D * x
    let d_reshaped = mlxcel_core::reshape(d, &[1, 1, d_inner]);
    let d_contrib = mlxcel_core::multiply(&d_reshaped, x);
    let y = mlxcel_core::add(&y, &d_contrib);

    // Final state is the last timestep's state.
    (
        y,
        current_state.expect("the graph scan requires a non-empty sequence"),
    )
}

// Jamba Mamba Mixer.
#[allow(dead_code)]
struct JambaMambaMixer {
    hidden_size: usize,
    intermediate_size: usize,
    ssm_state_size: usize,
    conv_kernel_size: usize,
    time_step_rank: usize,

    in_proj: UnifiedLinear,
    conv_weight: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    x_proj: UnifiedLinear,
    dt_proj: Linear, // dt_proj is NOT quantized in the model weights
    out_proj: UnifiedLinear,

    dt_layernorm: RMSNorm,
    b_layernorm: RMSNorm,
    c_layernorm: RMSNorm,

    /// `A = -exp(A_log)` in float32, from [`ssm_a_from_log`] at load (#3057).
    a: UniquePtr<MlxArray>,
    d_param: UniquePtr<MlxArray>,
}

impl JambaMambaMixer {
    /// `A` in the dtype the scan reads it in, as `MambaBlock::scan_a` does:
    /// the activation dtype, which rounds a bf16 or float32 model exactly as
    /// `exp` of its `A_log` always did, except f16, which cannot hold `A`
    /// (`exp(A_log)` overflows past 11.09). There `A` stays float32; the fused
    /// scan reads it as is and the graph scans round only the decay back.
    fn scan_a(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(x);
        if dtype == mlxcel_core::dtype::FLOAT16 {
            mlxcel_core::copy(&self.a)
        } else {
            mlxcel_core::astype(&self.a, dtype)
        }
    }

    fn ssm_step(
        &self,
        x: &MlxArray,
        a: &MlxArray,
        state: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let batch = shape[0];
        let seq_len = shape[1];

        // deltaBC = x_proj(x)
        let delta_bc = self.x_proj.forward(x);

        // Split into delta, B, C
        let delta = slice_axis(&delta_bc, -1, 0, self.time_step_rank as i32);
        let b = slice_axis(
            &delta_bc,
            -1,
            self.time_step_rank as i32,
            (self.time_step_rank + self.ssm_state_size) as i32,
        );
        let c = slice_axis(
            &delta_bc,
            -1,
            (self.time_step_rank + self.ssm_state_size) as i32,
            -1,
        );

        // Apply layernorms
        let delta = self.dt_layernorm.forward(&delta);
        let b = self.b_layernorm.forward(&b);
        let c = self.c_layernorm.forward(&c);

        // delta = softplus(dt_proj(delta))
        let delta = mlxcel_core::softplus(&self.dt_proj.forward(&delta));

        // Fused selective scan: one kernel walks every timestep of the layer,
        // for prefill and decode alike so the two stay numerically consistent.
        // On Metal (issue #2005) and ROCm (issue #2069) it carries the state
        // in float32 registers; on CUDA (issue #1981) it rounds each step
        // exactly as the graph scan below does, so output is unchanged there.
        // The graph scan remains for mixed-dtype inputs on CUDA, the CPU and
        // `MLXCEL_MAMBA1_SCAN_KERNEL=0`.
        if !graph_scan_forced()
            && mlxcel_core::mamba1_scan_kernel_accepts(x, &delta, &b, &c, a, &self.d_param)
        {
            let zeros;
            let state_in = match state {
                Some(s) => s,
                None => {
                    zeros = mlxcel_core::zeros(
                        &[
                            batch,
                            self.intermediate_size as i32,
                            self.ssm_state_size as i32,
                        ],
                        mlxcel_core::dtype::FLOAT32,
                    );
                    zeros.as_ref().unwrap()
                }
            };
            let mut y = UniquePtr::null();
            let mut state_out = UniquePtr::null();
            mlxcel_core::mamba1_selective_scan(
                x,
                &delta,
                &b,
                &c,
                a,
                &self.d_param,
                state_in,
                &mut y,
                &mut state_out,
            )
            .expect(
                "mamba1_scan_kernel_accepts() checked the port, so the launcher must not refuse",
            );
            return (y, state_out);
        }

        #[cfg(test)]
        GRAPH_SCAN_STEPS.with(|n| n.set(n.get() + seq_len as usize));

        if seq_len == 1 {
            // new_state = (delta * x)[..., None] * B[..., None, :]
            let delta_x = mlxcel_core::multiply(&delta, x);
            let delta_x_exp = mlxcel_core::reshape(
                &delta_x,
                &[batch, seq_len, self.intermediate_size as i32, 1],
            );
            let b_exp = mlxcel_core::reshape(&b, &[batch, seq_len, 1, self.ssm_state_size as i32]);
            let new_state = mlxcel_core::multiply(&delta_x_exp, &b_exp);

            // dtA = exp(delta[..., None] * A)
            let delta_exp =
                mlxcel_core::reshape(&delta, &[batch, seq_len, self.intermediate_size as i32, 1]);
            let dt_a = decay_in_activation_dtype(&mlxcel_core::multiply(&delta_exp, a), x);

            let new_state_t = mlxcel_core::squeeze_axis(&new_state, 1);
            let dt_a_t = mlxcel_core::squeeze_axis(&dt_a, 1);
            let updated_t = if let Some(prev) = state {
                let prev_contrib = mlxcel_core::multiply(prev, &dt_a_t);
                mlxcel_core::add(&prev_contrib, &new_state_t)
            } else {
                new_state_t
            };

            let c_t = mlxcel_core::squeeze_axis(&c, 1);
            let c_exp = mlxcel_core::reshape(&c_t, &[batch, self.ssm_state_size as i32, 1]);
            let y = mlxcel_core::matmul(&updated_t, &c_exp);
            let y = mlxcel_core::squeeze_axis(&y, -1);
            let y = mlxcel_core::expand_dims(&y, 1);

            let d_reshaped =
                mlxcel_core::reshape(&self.d_param, &[1, 1, self.intermediate_size as i32]);
            let d_contrib = mlxcel_core::multiply(&d_reshaped, x);
            let y = mlxcel_core::add(&y, &d_contrib);

            return (y, updated_t);
        }

        graph_selective_scan(x, &delta, &b, &c, a, &self.d_param, state, GRAPH_SCAN_BLOCK)
    }

    fn forward(
        &self,
        x: &MlxArray,
        mut cache: Option<&mut JambaMambaCache>,
    ) -> UniquePtr<MlxArray> {
        let conv_state = cache.as_ref().and_then(|c| {
            c.conv_state
                .as_ref()
                .and_then(|s| s.as_ref().map(mlxcel_core::copy))
        });
        let ssm_state = cache.as_ref().and_then(|c| {
            c.ssm_state
                .as_ref()
                .and_then(|s| s.as_ref().map(mlxcel_core::copy))
        });

        // xz = in_proj(x)
        let xz = self.in_proj.forward(x);
        let mid = self.intermediate_size as i32;
        let x_part = slice_axis(&xz, -1, 0, mid);
        let z = slice_axis(&xz, -1, mid, mid * 2);

        // Conv with padding
        let shape = mlxcel_core::array_shape(&x_part);
        let k = self.conv_kernel_size;
        let padded_input = if let Some(ref conv_st) = conv_state {
            concatenate(conv_st, &x_part, 1)
        } else {
            let pad_arr = mlxcel_core::zeros(
                &[shape[0], (k - 1) as i32, shape[2]],
                mlxcel_core::array_dtype(&x_part),
            );
            concatenate(&pad_arr, &x_part, 1)
        };

        // Depthwise conv1d
        let conv_out = mlxcel_core::conv1d(
            &padded_input,
            &self.conv_weight,
            1,
            0,
            1,
            self.intermediate_size as i32,
        );
        let conv_out = if let Some(ref b) = self.conv_bias {
            let b_reshaped = mlxcel_core::reshape(b, &[1, 1, -1]);
            mlxcel_core::add(&conv_out, &b_reshaped)
        } else {
            conv_out
        };

        // Update conv cache.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded_input is not held until the caches are evaluated.
        if let Some(c) = cache.as_deref_mut() {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &padded_input,
                (k - 1) as i32,
            ));
        }

        let x_conv = silu(&conv_out);

        // SSM
        let a = self.scan_a(&x_conv);
        let (y, new_ssm_state) = self.ssm_step(&x_conv, &a, ssm_state.as_deref());

        // Update SSM state
        if let Some(c) = cache {
            c.ssm_state = Some(new_ssm_state);
        }

        // Output: out_proj(silu(z) * y)
        let z_act = silu(&z);
        let gated = mlxcel_core::multiply(&z_act, &y);
        self.out_proj.forward(&gated)
    }
}

// Temporal Block Enum.
enum TemporalBlock {
    Attention(JambaAttention),
    Mamba(JambaMambaMixer),
}

// Decoder Layer.
#[allow(dead_code)]
struct JambaDecoderLayer {
    is_attn: bool,
    temporal: TemporalBlock,
    feed_forward: FeedForward,
    input_layernorm: RMSNorm,
    pre_ff_layernorm: RMSNorm,
}

impl JambaDecoderLayer {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut JambaLayerCache],
    ) -> UniquePtr<MlxArray> {
        let h_norm = self.input_layernorm.forward(x);
        let h = match &self.temporal {
            TemporalBlock::Attention(attn) => {
                let mut rows = caches
                    .iter_mut()
                    .map(|cache| match &mut **cache {
                        JambaLayerCache::Attention(kv) => kv,
                        JambaLayerCache::Mamba(_) => {
                            panic!("Jamba attention layer received a Mamba cache")
                        }
                    })
                    .collect::<Vec<_>>();
                attn.forward_batched_decode(&h_norm, &mut rows)
            }
            TemporalBlock::Mamba(mamba) => {
                let conv = caches
                    .iter()
                    .map(|cache| match &**cache {
                        JambaLayerCache::Mamba(cache) => cache.conv_state.as_deref(),
                        JambaLayerCache::Attention(_) => {
                            panic!("Jamba Mamba layer received an attention cache")
                        }
                    })
                    .collect::<Vec<_>>();
                let ssm = caches
                    .iter()
                    .map(|cache| match &**cache {
                        JambaLayerCache::Mamba(cache) => cache.ssm_state.as_deref(),
                        JambaLayerCache::Attention(_) => {
                            panic!("Jamba Mamba layer received an attention cache")
                        }
                    })
                    .collect::<Vec<_>>();
                let mut stacked = JambaMambaCache {
                    conv_state: stack_optional_rows(&conv).into_option(),
                    ssm_state: stack_optional_rows(&ssm).into_option(),
                };
                let out = mamba.forward(&h_norm, Some(&mut stacked));
                let conv = split_rows(
                    stacked
                        .conv_state
                        .as_deref()
                        .expect("Jamba Mamba forward populates conv state"),
                    caches.len(),
                );
                let ssm = split_rows(
                    stacked
                        .ssm_state
                        .as_deref()
                        .expect("Jamba Mamba forward populates SSM state"),
                    caches.len(),
                );
                for ((cache, conv), ssm) in caches.iter_mut().zip(conv).zip(ssm) {
                    let JambaLayerCache::Mamba(cache) = &mut **cache else {
                        unreachable!("Jamba cache variants were prevalidated")
                    };
                    cache.conv_state = Some(conv);
                    cache.ssm_state = Some(ssm);
                }
                out
            }
        };

        let r = mlxcel_core::add(x, &h);
        let ff_norm = self.pre_ff_layernorm.forward(&r);
        let ff_out = self.feed_forward.forward(&ff_norm);
        mlxcel_core::add(&r, &ff_out)
    }

    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut JambaLayerCache,
    ) -> UniquePtr<MlxArray> {
        let h_norm = self.input_layernorm.forward(x);

        let h = match (&self.temporal, cache) {
            (TemporalBlock::Attention(attn), JambaLayerCache::Attention(kv_cache)) => {
                attn.forward(&h_norm, mask, Some(kv_cache))
            }
            (TemporalBlock::Attention(attn), _) => attn.forward(&h_norm, mask, None),
            (TemporalBlock::Mamba(mamba), JambaLayerCache::Mamba(mamba_cache)) => {
                mamba.forward(&h_norm, Some(mamba_cache))
            }
            (TemporalBlock::Mamba(mamba), _) => mamba.forward(&h_norm, None),
        };

        let r = mlxcel_core::add(x, &h);
        let ff_norm = self.pre_ff_layernorm.forward(&r);
        let ff_out = self.feed_forward.forward(&ff_norm);
        mlxcel_core::add(&r, &ff_out)
    }
}

// Jamba Model Backbone.
struct JambaModelBackbone {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<JambaDecoderLayer>,
    final_layernorm: RMSNorm,
    layers_block_type: Vec<String>,
}

impl JambaModelBackbone {
    fn forward(
        &self,
        inputs: &MlxArray,
        caches: Option<&mut [JambaLayerCache]>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(inputs);

        // No attention mask: the prefill mask would be plain bottom-right
        // causal (full attention, no window), so the attention layers take
        // MLX's maskless causal SDPA for multi-token inputs instead of reading
        // an `[L, L + offset]` array, as mlx-lm passes `"causal"`.
        let mask: Option<UniquePtr<MlxArray>> = None;

        if let Some(cache_slice) = caches {
            for (layer, cache) in self.layers.iter().zip(cache_slice.iter_mut()) {
                h = layer.forward(&h, mask.as_deref(), cache);
            }
        } else {
            // No cache - create temporary caches
            let mut temp_caches: Vec<JambaLayerCache> = self
                .layers_block_type
                .iter()
                .map(|t| {
                    if t == "attention" {
                        JambaLayerCache::Attention(KVCache::new())
                    } else {
                        JambaLayerCache::Mamba(JambaMambaCache::new())
                    }
                })
                .collect();
            for (layer, cache) in self.layers.iter().zip(temp_caches.iter_mut()) {
                h = layer.forward(&h, mask.as_deref(), cache);
            }
        }

        self.final_layernorm.forward(&h)
    }
}

const JAMBA_MAMBA_SLOTS: [&str; 2] = ["conv_state", "ssm_state"];

pub(crate) const JAMBA_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "jamba",
    label: "Jamba",
    encoding: LayerStateEncoding::RecurrentHybrid {
        attention: Some("attention"),
        attention_modes: false,
        rotating: None,
        recurrent: Some("mamba"),
        skip_empty_index: false,
    },
};

impl LayerStateCodec for JambaLayerCache {
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String> {
        if matches!(layer, LayerState::Kv(_) | LayerState::Recurrent(_)) {
            Ok(())
        } else {
            Err(format!(
                "Jamba forward over a {} layer {layer_idx}: expected full or recurrent state",
                layer.storage_name()
            ))
        }
    }

    fn take_from_layer_state(layer: &mut LayerState) -> Self {
        match layer {
            LayerState::Recurrent(state) => JambaLayerCache::Mamba(JambaMambaCache {
                conv_state: state.take(JAMBA_MAMBA_SLOTS[0]),
                ssm_state: state.take(JAMBA_MAMBA_SLOTS[1]),
            }),
            _ => match std::mem::replace(layer, LayerState::Empty) {
                LayerState::Kv(kv) => JambaLayerCache::Attention(kv),
                _ => unreachable!("every layer was checked above"),
            },
        }
    }

    fn return_to_layer_state(self, layer: &mut LayerState) {
        match (layer, self) {
            (LayerState::Recurrent(state), JambaLayerCache::Mamba(mc)) => {
                state.put(JAMBA_MAMBA_SLOTS[0], mc.conv_state);
                state.put(JAMBA_MAMBA_SLOTS[1], mc.ssm_state);
            }
            (layer, JambaLayerCache::Attention(kv)) => *layer = LayerState::Kv(kv),
            (layer, JambaLayerCache::Mamba(mc)) => {
                let mut state = RecurrentState::with_slots(&JAMBA_MAMBA_SLOTS);
                state.put(JAMBA_MAMBA_SLOTS[0], mc.conv_state);
                state.put(JAMBA_MAMBA_SLOTS[1], mc.ssm_state);
                *layer = LayerState::Recurrent(state);
            }
        }
    }
}

// Full Jamba Model.

pub struct JambaModel {
    config: JambaConfig,
    model: JambaModelBackbone,
    lm_head: Option<UnifiedLinear>,
    /// Fallback slot for id-less bare `forward` calls (CLI / benchmarks).
    fallback: RefCell<Vec<JambaLayerCache>>,
}

impl JambaModel {
    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    pub fn make_caches(&self) -> Vec<JambaLayerCache> {
        self.model
            .layers_block_type
            .iter()
            .map(|t| {
                if t == "attention" {
                    JambaLayerCache::Attention(KVCache::new())
                } else {
                    JambaLayerCache::Mamba(JambaMambaCache::new())
                }
            })
            .collect()
    }

    pub fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: Option<&mut [JambaLayerCache]>,
    ) -> UniquePtr<MlxArray> {
        let out = self.model.forward(inputs, caches);
        self.logits_from_hidden(&out)
    }

    fn batch_states_uniform(&self, rows: &[Vec<JambaLayerCache>]) -> bool {
        assert!(
            rows.iter().all(|row| row.len() == self.model.layers.len()),
            "Jamba batched decode cache cardinality must match layer count"
        );
        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            if layer.is_attn {
                assert!(
                    rows.iter()
                        .all(|row| matches!(row[layer_idx], JambaLayerCache::Attention(_))),
                    "Jamba batched decode cache kind mismatch at layer {layer_idx}"
                );
                continue;
            }
            assert!(
                rows.iter()
                    .all(|row| matches!(row[layer_idx], JambaLayerCache::Mamba(_))),
                "Jamba batched decode cache kind mismatch at layer {layer_idx}"
            );
            let conv = rows
                .iter()
                .map(|row| match &row[layer_idx] {
                    JambaLayerCache::Mamba(cache) => cache.conv_state.as_deref(),
                    JambaLayerCache::Attention(_) => unreachable!(),
                })
                .collect::<Vec<_>>();
            let ssm = rows
                .iter()
                .map(|row| match &row[layer_idx] {
                    JambaLayerCache::Mamba(cache) => cache.ssm_state.as_deref(),
                    JambaLayerCache::Attention(_) => unreachable!(),
                })
                .collect::<Vec<_>>();
            if !optional_rows_uniform(&conv) || !optional_rows_uniform(&ssm) {
                return false;
            }
        }
        true
    }

    fn forward_batched_decode_with_caches(
        &self,
        input_ids: &MlxArray,
        rows: &mut [Vec<JambaLayerCache>],
    ) -> UniquePtr<MlxArray> {
        let mut h = self.model.embed_tokens.forward(input_ids);
        for (layer_idx, layer) in self.model.layers.iter().enumerate() {
            let mut caches = rows
                .iter_mut()
                .map(|row| &mut row[layer_idx])
                .collect::<Vec<_>>();
            h = layer.forward_batched_decode(&h, &mut caches);
        }
        let h = self.model.final_layernorm.forward(&h);
        self.logits_from_hidden(&h)
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only: the backbone's
    /// final-normed hidden state is sliced before the LM head, which acts per
    /// position.
    pub fn last_logits_with_caches(
        &self,
        inputs: &MlxArray,
        caches: Option<&mut [JambaLayerCache]>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let out = self.model.forward(inputs, caches);
        let row = mlxcel_core::generate::logits_at_position(&out, last_pos);
        self.logits_from_hidden(&row)
    }

    /// LM head (or the tied embedding) over normalized hidden states.
    fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref head) = self.lm_head {
            head.forward(h)
        } else {
            self.model.embed_tokens.as_linear(h)
        }
    }

    /// Return the classification of every layer in the full Jamba stack, so
    /// a pipeline stage can construct one [`JambaLayerCache`] per local
    /// layer without importing `JambaModelBackbone` internals.
    ///
    /// Used by: Jamba pipeline stage executor
    pub fn layer_block_types(&self) -> &[String] {
        &self.model.layers_block_type
    }

    /// Run a pipeline-stage forward pass that only touches layers in
    /// `layer_range`. `has_embedding` decides whether `inputs` is treated
    /// as token IDs (and embedded on the fly) or as hidden states carried
    /// in from the previous stage. `has_lm_head` decides whether the final
    /// norm and LM head are applied on the way out.
    ///
    /// Because SSM state is carried across tokens inside each Mamba block,
    /// the entire layer range (and therefore every SSM block within it)
    /// must be evaluated on the same stage — callers must never split an
    /// individual Mamba block across stages. See the module-level design
    /// note on the Jamba pipeline stage executor for details.
    ///
    /// Used by: Jamba pipeline stage executor
    pub fn forward_stage(
        &self,
        inputs: &MlxArray,
        layer_range: std::ops::Range<usize>,
        has_embedding: bool,
        has_lm_head: bool,
        caches: &mut [JambaLayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_stage_last_row(
            inputs,
            layer_range,
            has_embedding,
            has_lm_head,
            caches,
            None,
        )
    }

    /// [`Self::forward_stage`] for a request that samples only hidden row
    /// `last_pos` (a prefill): the final stage slices that row before the final
    /// norm and LM head and returns `[B, 1, vocab]` logits (#3081). `None`
    /// projects every position; a non-final stage ignores `last_pos`.
    ///
    /// Used by: Jamba pipeline stage executor
    pub fn forward_stage_last_row(
        &self,
        inputs: &MlxArray,
        layer_range: std::ops::Range<usize>,
        has_embedding: bool,
        has_lm_head: bool,
        caches: &mut [JambaLayerCache],
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            layer_range.end - layer_range.start,
            "jamba forward_stage: cache count must match layer range length"
        );

        // Stage input: either embed tokens or accept hidden states as-is.
        let mut h = if has_embedding {
            self.model.embed_tokens.forward(inputs)
        } else {
            mlxcel_core::copy(inputs)
        };

        // No attention mask, the same dispatch as the single-process model
        // (`JambaModelBackbone::forward`): the prefill mask would be plain
        // bottom-right causal, so the attention layers take MLX's causal mode
        // for a multi-token forward (#3072). A stage that built an array mask
        // ran a different SDPA from the dense model (#2654).
        let mask: Option<UniquePtr<MlxArray>> = None;

        for (local, abs) in layer_range.clone().enumerate() {
            h = self.model.layers[abs].forward(&h, mask.as_deref(), &mut caches[local]);
        }

        if has_lm_head {
            let h = match last_pos {
                Some(pos) => mlxcel_core::generate::logits_at_position(&h, pos),
                None => h,
            };
            let h = self.model.final_layernorm.forward(&h);
            if let Some(ref head) = self.lm_head {
                head.forward(&h)
            } else {
                self.model.embed_tokens.as_linear(&h)
            }
        } else {
            h
        }
    }

    /// Load model from safetensors files
    pub fn load(model_path: &str) -> Result<(Self, JambaConfig), Box<dyn std::error::Error>> {
        Self::load_for_layers(model_path, 0..usize::MAX)
    }

    pub(crate) fn load_for_layers(
        model_path: &str,
        layers: std::ops::Range<usize>,
    ) -> Result<(Self, JambaConfig), Box<dyn std::error::Error>> {
        let path = Path::new(model_path);

        // Load config
        tracing::info!("[Jamba] Loading config...");
        let config_path = path.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)?;
        let config_str = super::sanitize_config_json(&config_str);
        let mut config: JambaConfig = serde_json::from_str(&config_str)?;
        config.post_init();
        tracing::info!(
            "[Jamba] Config loaded: {} layers ({} attention, {} mamba)",
            config.num_hidden_layers,
            config
                .get_layers_block_type()
                .iter()
                .filter(|t| *t == "attention")
                .count(),
            config
                .get_layers_block_type()
                .iter()
                .filter(|t| *t == "mamba")
                .count()
        );

        // Load weights
        tracing::info!("[Jamba] Loading weights from safetensors...");
        let weights = crate::models::load_text_weights(path, None)?;

        // Process weights
        let weights = Self::sanitize_weights(weights, &config);

        // Build model
        tracing::info!("[Jamba] Building model...");
        let model = Self::build_for_layers(config.clone(), weights, layers)?;

        tracing::info!("[Jamba] Model loaded successfully");
        Ok((model, config))
    }

    fn sanitize_weights(mut weights: WeightMap, config: &JambaConfig) -> WeightMap {
        // Handle conv1d weight transpose
        let keys: Vec<String> = weights.keys().cloned().collect();
        for k in keys {
            if k.contains("conv1d.weight")
                && let Some(v) = weights.get(&k)
            {
                let shape = mlxcel_core::array_shape(v);
                if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                    let transposed = mlxcel_core::swap_axes(v, -1, -2);
                    weights.insert(k, transposed);
                }
            }
        }

        // Remove lm_head if tie_word_embeddings
        if config.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }

        // The per-expert (`experts.{idx}`) to stacked (`switch_mlp`) remap that
        // used to live here carried `.weight` alone, so a quantized per-expert
        // export lost its `.scales` / `.biases` and the layer was then built
        // dense from packed `uint32` (#974). `from_weights` now handles both
        // layouts, through `stack_experts_in_range` on CUDA and
        // `SwitchLinear::from_weights` elsewhere. Both stack all three planes and
        // derive the same expert keys from the `{root}.switch_mlp.{proj}` prefix
        // this loop used to write, and both also run for `from_weights` callers
        // that never went through `sanitize_weights`, which this loop did not.

        weights
    }

    pub fn from_weights(
        config: JambaConfig,
        weights: WeightMap,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::build_for_layers(config, weights, 0..usize::MAX)
    }

    fn build_for_layers(
        config: JambaConfig,
        mut weights: WeightMap,
        layers: std::ops::Range<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Bound the declared mode before any loader consumes it (#973, #974).
        // Every Jamba loader below builds affine planes: `UnifiedLinear`,
        // `UnifiedEmbedding` and `SwitchGLU` take the `"affine"` entry points,
        // and `FusedQKVLinear` infers affine from the `.biases` planes an affine
        // export carries. An unparseable mode reaches MLX verbatim and
        // a block-float one would be silently reinterpreted as affine, and both
        // cross the cxx bridge as an uncatchable abort at the first forward pass
        // rather than a load error. Refuse them here instead, naming the mode.
        let mode = config.quantization_mode();
        mlxcel_core::layers::validate_quantization_mode(mode)?;
        if mode != "affine" {
            return Err(format!(
                "quantization.mode is {mode:?}, but every Jamba projection and expert plane \
                 is built as affine, so a block-float checkpoint would be reinterpreted as \
                 affine and abort inside the kernel instead of failing here. Only \"affine\" \
                 is supported for this architecture"
            )
            .into());
        }

        // This map is owned but lives until the last layer is built, so on CUDA
        // the per-expert planes are stacked, and their sources released, here
        // rather than by the shared `SwitchLinear` loader below (#4211).
        let stacked = stack_experts_in_range(
            &mut weights,
            layers.start..layers.end.min(config.num_hidden_layers),
            Some(config.num_experts),
        )?;

        // A malformed quantization config can still reject a stacked bank.
        // Drop the map and any partially built layers before trimming.
        let result = Self::build_from_prepared(config, weights);
        if stacked {
            return crate::models::switch_layers::finish_stack_cache(result, None);
        }
        result
    }

    fn build_from_prepared(
        config: JambaConfig,
        mut weights: WeightMap,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let layers_block_type = config.get_layers_block_type();

        // Get quantization parameters
        let group_size = config.group_size();
        let bits = config.bits();

        // Build quantized embeddings
        let embed_tokens =
            UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", group_size, bits)?;

        // Build layers
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (i, layer_type) in layers_block_type.iter().enumerate() {
            let prefix = format!("model.layers.{}", i);
            let is_attn = layer_type == "attention";

            // Build temporal block
            let temporal = if is_attn {
                let head_dim = config.get_head_dim();
                let qkv_proj = FusedQKVLinear::from_weights_separate(
                    &weights,
                    &format!("{}.self_attn", prefix),
                    group_size,
                    bits,
                    config.num_attention_heads as i32,
                    config.num_key_value_heads as i32,
                    head_dim as i32,
                )?;
                let o_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.self_attn.o_proj", prefix),
                    group_size,
                    bits,
                )?;

                TemporalBlock::Attention(JambaAttention {
                    qkv_proj,
                    o_proj,
                    n_heads: config.num_attention_heads,
                    n_kv_heads: config.num_key_value_heads,
                    head_dim,
                    scale: (head_dim as f32).powf(-0.5),
                })
            } else {
                let mamba_prefix = format!("{}.mamba", prefix);

                let in_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.in_proj", mamba_prefix),
                    group_size,
                    bits,
                )?;
                let out_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.out_proj", mamba_prefix),
                    group_size,
                    bits,
                )?;
                let x_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.x_proj", mamba_prefix),
                    group_size,
                    bits,
                )?;
                // dt_proj is NOT quantized in the model
                let dt_proj = load_linear(&mut weights, &format!("{}.dt_proj", mamba_prefix))?;

                let conv_weight = weights
                    .remove(&format!("{}.conv1d.weight", mamba_prefix))
                    .ok_or(format!("Missing conv1d weight for layer {}", i))?;
                let conv_bias = weights.remove(&format!("{}.conv1d.bias", mamba_prefix));

                let dt_norm_weight = weights
                    .remove(&format!("{}.dt_layernorm.weight", mamba_prefix))
                    .ok_or(format!("Missing dt_layernorm for layer {}", i))?;
                let b_norm_weight = weights
                    .remove(&format!("{}.b_layernorm.weight", mamba_prefix))
                    .ok_or(format!("Missing b_layernorm for layer {}", i))?;
                let c_norm_weight = weights
                    .remove(&format!("{}.c_layernorm.weight", mamba_prefix))
                    .ok_or(format!("Missing c_layernorm for layer {}", i))?;

                let a_log = weights
                    .remove(&format!("{}.A_log", mamba_prefix))
                    .ok_or(format!("Missing A_log for layer {}", i))?;
                let d_param = weights
                    .remove(&format!("{}.D", mamba_prefix))
                    .ok_or(format!("Missing D for layer {}", i))?;

                TemporalBlock::Mamba(JambaMambaMixer {
                    hidden_size: config.hidden_size,
                    intermediate_size: config.get_mamba_intermediate_size(),
                    ssm_state_size: config.mamba_d_state,
                    conv_kernel_size: config.mamba_d_conv,
                    time_step_rank: config.mamba_dt_rank,
                    in_proj,
                    conv_weight,
                    conv_bias,
                    x_proj,
                    dt_proj,
                    out_proj,
                    dt_layernorm: RMSNorm::new(dt_norm_weight, config.rms_norm_eps),
                    b_layernorm: RMSNorm::new(b_norm_weight, config.rms_norm_eps),
                    c_layernorm: RMSNorm::new(c_norm_weight, config.rms_norm_eps),
                    a: ssm_a_from_log(&a_log),
                    d_param,
                })
            };

            // Build feed forward (MLP or MoE)
            let feed_forward = if config.is_expert_layer(i) {
                let router = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.feed_forward.router", prefix),
                    group_size,
                    bits,
                )?;

                // The shared loader branches on `.scales` presence, so a
                // quantized expert plane reaches `gather_qmm` instead of being
                // handed to `gather_mm` as raw packed `uint32`. It bounds the
                // declared `group_size` / `bits` pair and the affine/`.biases`
                // pairing before storing anything derived from them, and it
                // accepts both the pre-stacked `switch_mlp` layout and the
                // per-expert `experts.{idx}` one. The error it returns already
                // names the full tensor prefix, so no layer wrapper is needed.
                let bank = format!("{prefix}.feed_forward.switch_mlp");
                let switch_mlp = SwitchGLU::from_weights(&weights, &bank, group_size, bits)?;
                switch_mlp.check_expert_count(&bank, config.num_experts)?;

                FeedForward::MoE(JambaSparseMoeBlock {
                    router,
                    switch_mlp,
                    num_experts_per_tok: config.num_experts_per_tok,
                })
            } else {
                let gate_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.feed_forward.gate_proj", prefix),
                    group_size,
                    bits,
                )?;
                let up_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.feed_forward.up_proj", prefix),
                    group_size,
                    bits,
                )?;
                let down_proj = UnifiedLinear::from_weights(
                    &weights,
                    &format!("{}.feed_forward.down_proj", prefix),
                    group_size,
                    bits,
                )?;

                FeedForward::MLP(JambaMLP {
                    gate_proj,
                    up_proj,
                    down_proj,
                })
            };

            // Build norms
            let input_norm_weight = weights
                .remove(&format!("{}.input_layernorm.weight", prefix))
                .ok_or(format!("Missing input_layernorm for layer {}", i))?;
            let pre_ff_norm_weight = weights
                .remove(&format!("{}.pre_ff_layernorm.weight", prefix))
                .ok_or(format!("Missing pre_ff_layernorm for layer {}", i))?;

            layers.push(JambaDecoderLayer {
                is_attn,
                temporal,
                feed_forward,
                input_layernorm: RMSNorm::new(input_norm_weight, config.rms_norm_eps),
                pre_ff_layernorm: RMSNorm::new(pre_ff_norm_weight, config.rms_norm_eps),
            });
        }

        // Final norm
        let final_norm_weight = weights
            .remove("model.final_layernorm.weight")
            .ok_or("Missing final_layernorm weight")?;
        let final_layernorm = RMSNorm::new(final_norm_weight, config.rms_norm_eps);

        // LM head (quantized if not tied)
        let lm_head = if !config.tie_word_embeddings {
            Some(UnifiedLinear::from_weights(
                &weights, "lm_head", group_size, bits,
            )?)
        } else {
            None
        };

        // Create internal caches for LanguageModel trait compatibility
        let internal_caches: Vec<JambaLayerCache> = layers_block_type
            .iter()
            .map(|t| {
                if t == "attention" {
                    JambaLayerCache::Attention(KVCache::new())
                } else {
                    JambaLayerCache::Mamba(JambaMambaCache::new())
                }
            })
            .collect();

        let model = JambaModelBackbone {
            embed_tokens,
            layers,
            final_layernorm,
            layers_block_type,
        };

        Ok(Self {
            config,
            model,
            lm_head,
            fallback: RefCell::new(internal_caches),
        })
    }
}

/// Helper to load a Linear layer from weights
fn load_linear(
    weights: &mut WeightMap,
    prefix: &str,
) -> Result<Linear, Box<dyn std::error::Error>> {
    let weight = weights
        .remove(&format!("{}.weight", prefix))
        .ok_or(format!("Missing weight for {}", prefix))?;
    let bias = weights.remove(&format!("{}.bias", prefix));
    Ok(Linear::new(weight, bias))
}

// LanguageModel trait implementation.
impl LanguageModel for JambaModel {
    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, Some(&mut fallback))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = JambaModel::make_caches(self);
        (0..self.config.num_hidden_layers)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.model
                .layers_block_type
                .iter()
                .map(|t| {
                    if t == "attention" {
                        LayerStateKind::Full
                    } else {
                        LayerStateKind::Recurrent
                    }
                })
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            self.model
                .layers_block_type
                .iter()
                .map(|t| {
                    if t == "attention" {
                        LayerState::Kv(KVCache::new())
                    } else {
                        LayerState::Recurrent(RecurrentState::with_slots(&JAMBA_MAMBA_SLOTS))
                    }
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(JAMBA_LAYER_STATE_SNAPSHOT)
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Attention layers keep an FP16 `KVCache`; Mamba layers none.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        let block_types = &self.model.layers_block_type;
        crate::models::model_owned::table_less_storage_modes(self.config.num_hidden_layers, |idx| {
            if block_types.get(idx).is_some_and(|t| t == "attention") {
                LayerStateKind::Full
            } else {
                LayerStateKind::Recurrent
            }
        })
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Padding tokens corrupt Mamba recurrent state in hybrid architecture
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = JambaModel::make_caches(self);
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        check_forward_rows("Jamba", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            let mut caches = LentStates::<JambaLayerCache>::take(state)?;
            return Ok(match request.last_pos {
                Some(last_pos) => {
                    self.last_logits_with_caches(request.input_ids, Some(&mut caches), last_pos)
                }
                None => self.forward_with_caches(request.input_ids, Some(&mut caches)),
            });
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Jamba forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentStates<'_, JambaLayerCache>> = rows
            .iter_mut()
            .map(|state| LentStates::<JambaLayerCache>::take(state))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<JambaLayerCache>> =
            lent.iter_mut().map(LentStates::take_vec).collect();
        let logits = if shape[1] != 1
            || request.mask.is_some()
            || !self.batch_states_uniform(&typed)
        {
            let outputs: Vec<_> = typed
                .iter_mut()
                .enumerate()
                .map(|(row, caches)| {
                    let input = mlxcel_core::slice(
                        request.input_ids,
                        &[row as i32, 0],
                        &[row as i32 + 1, shape[1]],
                    );
                    self.forward_with_caches(&input, Some(caches))
                })
                .collect();
            mlxcel_core::concatenate_many(&outputs.iter().map(|row| &**row).collect::<Vec<_>>(), 0)
        } else {
            self.forward_batched_decode_with_caches(request.input_ids, &mut typed)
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
            "Jamba",
            input_ids,
            seq_ids,
            batch_caches.len(),
        );
        if batch_caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, Some(&mut fallback))
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Jamba", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, Some(&mut fallback))
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.last_logits_with_caches(input_ids, Some(&mut fallback), last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Jamba", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.last_logits_with_caches(input_ids, Some(&mut fallback), last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("jamba")
    }
}

#[cfg(test)]
#[path = "jamba_tests.rs"]
pub(crate) mod tests;
