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

//! Kimi K3 text backbone (`model_type: "kimi_k3"`, `text_config.model_type:
//! "kimi_linear"`).
//!
//! The decoder reuses the Kimi Linear design (`src/models/kimi_linear.rs`)
//! and adds five mechanisms that module does not have:
//!
//! - **Fused-QKV KDA** with a full-rank output gate and a lower-bounded gate
//!   in the gated delta recurrence (`gate_lower_bound = -5.0`).
//! - **Gated q-LoRA NoPE MLA**: `q_a_proj -> q_a_layernorm -> q_b_proj` and a
//!   sigmoid output gate `g_proj` before `o_proj`; no rotation is applied to
//!   the `q_pe` / `k_pe` halves.
//! - **SiTU activation** everywhere a SwiGLU would be.
//! - **Latent MoE**: routed experts run on a `routed_expert_hidden_size`
//!   projection of the hidden state, followed by an RMSNorm and a projection
//!   back, with the shared experts on the full hidden size.
//! - **Attention Residuals**: every `attn_res_block_size` layers the running
//!   residual is frozen into a block list, and each sublayer input is a
//!   softmax mix of the frozen blocks and the current partial sum.
//!
//! `kimi_linear.rs` stays the reference for Kimi Linear 48B; the pieces
//! shared with it (`ShortConv1d`, `MultiLinear`, the `kv_b_proj`
//! decomposition) are borrowed from there rather than copied.
//!
//! Reference: https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py
//! (text backbone) and https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_k3.py
//! (the `language_model.` wrapper). Vision (#1342) and the tokenizer / chat
//! renderer (#1338) are separate.

use crate::models::conv_decode::{build_conv_decode_weight, short_conv_decode_step};
use crate::models::gated_delta::{
    QK_L2NORM_EPS, gated_delta_update_with_lower_bound, normalize_qk,
};
use crate::models::kimi_linear::{MultiLinear, Quantization, ShortConv1d};
use crate::models::switch_layers::{SwitchGLU, SwitchGluActivation, situ_activation};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::MlaPlaneDims;
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{silu, stack_arrays};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use super::model_owned::KvCacheLayerModes;

/// The KDA linear-attention tensor slots of a recurrent layer, in snapshot order.
const KIMI_K3_SLOTS: [&str; 2] = ["conv", "ssm"];

#[path = "kimi_k3_sanitize.rs"]
mod sanitize;

/// Epsilon of the MLA `q_a_layernorm` / `kv_a_layernorm`. The reference
/// builds both as `KimiRMSNorm(rank)` with the class default of `1e-6`
/// rather than `rms_norm_eps` (which is `1e-5` on the published config).
const MLA_LORA_NORM_EPS: f32 = 1e-6;

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct KimiK3LinearAttnConfig {
    /// 1-based indices of the KDA layers.
    pub kda_layers: Vec<usize>,
    /// 1-based indices of the MLA layers (informational; layer `i` is KDA iff
    /// `i + 1` is in `kda_layers`, otherwise MLA).
    #[serde(default)]
    pub full_attn_layers: Vec<usize>,
    pub num_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub short_conv_kernel_size: usize,
    /// Lower bound of the log-gate (published `-5.0`); `None` keeps the
    /// softplus gate of Kimi Linear.
    #[serde(default)]
    pub gate_lower_bound: Option<f32>,
    /// `g_proj` (`[P, hidden]`) instead of `g_b_proj(g_a_proj(x))`.
    #[serde(default)]
    pub use_full_rank_gate: bool,
}

fn default_conv_kernel() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize)]
pub struct KimiK3TextConfig {
    #[serde(default = "default_text_model_type")]
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Width of the dense MLP (layer 0 on the published config).
    pub intermediate_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Must be `"situ"`.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// SiTU `beta` (published `4.0`; the reference defaults to `1.0`).
    #[serde(default)]
    pub activation_situ_beta: Option<f32>,
    /// SiTU `linear_beta` (published `25.0`); `None` means no input tanh.
    #[serde(default)]
    pub activation_situ_linear_beta: Option<f32>,
    /// Attention Residuals block size (published `12`); `None` disables them.
    #[serde(default)]
    pub attn_res_block_size: Option<usize>,
    pub linear_attn_config: KimiK3LinearAttnConfig,
    /// q-LoRA rank (published `1536`); `None` means a plain `q_proj`.
    #[serde(default)]
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    /// Must be `true`.
    #[serde(default)]
    pub mla_use_nope: bool,
    #[serde(default)]
    pub mla_use_output_gate: bool,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default = "default_one_usize")]
    pub num_experts_per_token: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    /// Latent width the routed experts run on (published `3584`); `None`
    /// means the experts run on `hidden_size` with no down / up projection.
    #[serde(default)]
    pub routed_expert_hidden_size: Option<usize>,
    #[serde(default)]
    pub latent_moe_use_norm: bool,
    /// Must be `"sigmoid"`.
    #[serde(default = "default_sigmoid")]
    pub moe_router_activation_func: String,
    #[serde(default = "default_true")]
    pub moe_renormalize: bool,
    #[serde(default = "default_one_f32")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_one_usize")]
    pub moe_layer_freq: usize,
    #[serde(default = "default_true")]
    pub use_grouped_topk: bool,
    /// Must be `1` (grouped routing is not implemented for this family).
    #[serde(default = "default_one_usize")]
    pub num_expert_group: usize,
    /// Must be `1`.
    #[serde(default = "default_one_usize")]
    pub topk_group: usize,
    /// MTP heads; out of scope, their weights are dropped at load.
    #[serde(default)]
    pub num_nextn_predict_layers: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// MLX-style `quantization` block. Absent on the published checkpoint,
    /// whose only quantized planes are the compressed-tensors mxfp4 experts;
    /// honored for a future MLX affine conversion of the dense projections.
    #[serde(default)]
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

fn default_text_model_type() -> String {
    "kimi_linear".to_string()
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_hidden_act() -> String {
    "situ".to_string()
}
fn default_one_usize() -> usize {
    1
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_sigmoid() -> String {
    "sigmoid".to_string()
}
fn default_true() -> bool {
    true
}

impl KimiK3TextConfig {
    /// Reject the config values this port does not implement, naming the
    /// field, so a checkpoint that would otherwise load and produce fluent
    /// nonsense (a softmax router, a rotated MLA, a SwiGLU MLP) fails at
    /// load instead.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_act != "situ" {
            return Err(format!(
                "kimi_k3: text_config.hidden_act must be \"situ\", got {:?}",
                self.hidden_act
            ));
        }
        if self.moe_router_activation_func != "sigmoid" {
            return Err(format!(
                "kimi_k3: text_config.moe_router_activation_func must be \"sigmoid\", got {:?}",
                self.moe_router_activation_func
            ));
        }
        if !self.mla_use_nope {
            return Err(
                "kimi_k3: text_config.mla_use_nope must be true (the MLA path applies no rotation)"
                    .to_string(),
            );
        }
        if self.num_expert_group != 1 {
            return Err(format!(
                "kimi_k3: text_config.num_expert_group must be 1 (grouped routing is not \
                 implemented for this family), got {}",
                self.num_expert_group
            ));
        }
        if self.topk_group != 1 {
            return Err(format!(
                "kimi_k3: text_config.topk_group must be 1, got {}",
                self.topk_group
            ));
        }
        if self.attn_res_block_size == Some(0) {
            return Err(
                "kimi_k3: text_config.attn_res_block_size must be positive or null".to_string(),
            );
        }
        if self.moe_layer_freq == 0 {
            return Err("kimi_k3: text_config.moe_layer_freq must be positive".to_string());
        }
        if self.num_experts > 0 {
            // The router calls `argpartition(kth = k - 1)` and slices `[0, k)`
            // off the result, so a `k` of zero or one above `num_experts`
            // indexes past the score axis inside MLX rather than here.
            if self.num_experts_per_token == 0 {
                return Err(
                    "kimi_k3: text_config.num_experts_per_token must be at least 1 when \
                     num_experts is positive"
                        .to_string(),
                );
            }
            if self.num_experts_per_token > self.num_experts {
                return Err(format!(
                    "kimi_k3: text_config.num_experts_per_token ({}) exceeds num_experts ({})",
                    self.num_experts_per_token, self.num_experts
                ));
            }
        }
        if self.routed_expert_hidden_size == Some(0) {
            return Err(
                "kimi_k3: text_config.routed_expert_hidden_size must be positive or null"
                    .to_string(),
            );
        }
        if self.linear_attn_config.num_heads == 0
            || self.linear_attn_config.head_dim == 0
            || self.linear_attn_config.short_conv_kernel_size == 0
        {
            return Err(
                "kimi_k3: text_config.linear_attn_config num_heads, head_dim and \
                 short_conv_kernel_size must be positive"
                    .to_string(),
            );
        }
        if let Some(beta) = self.activation_situ_beta
            && !(beta.is_finite() && beta > 0.0)
        {
            return Err(format!(
                "kimi_k3: text_config.activation_situ_beta must be a positive finite number, got {beta}"
            ));
        }
        if let Some(lb) = self.activation_situ_linear_beta
            && !(lb.is_finite() && lb > 0.0)
        {
            return Err(format!(
                "kimi_k3: text_config.activation_situ_linear_beta must be a positive finite \
                 number or null, got {lb}"
            ));
        }
        if let Some(q) = &self.quantization {
            mlxcel_core::layers::validate_quantization_params(q.group_size, q.bits)
                .map_err(|e| format!("kimi_k3: text_config.quantization: {e}"))?;
        }
        Ok(())
    }

    pub fn group_size(&self) -> i32 {
        self.quantization.as_ref().map_or(64, |q| q.group_size)
    }
    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map_or(4, |q| q.bits)
    }
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }
    pub fn is_linear_layer(&self, idx: usize) -> bool {
        self.linear_attn_config.kda_layers.contains(&(idx + 1))
    }
    pub fn is_moe_layer(&self, idx: usize) -> bool {
        self.num_experts > 0
            && idx >= self.first_k_dense_replace
            && self.moe_layer_freq > 0
            && idx.is_multiple_of(self.moe_layer_freq)
    }
    pub fn delta_num_heads(&self) -> usize {
        self.linear_attn_config.num_heads
    }
    pub fn delta_head_dim(&self) -> usize {
        self.linear_attn_config.head_dim
    }
    pub fn delta_projection_dim(&self) -> usize {
        self.delta_num_heads() * self.delta_head_dim()
    }
    pub fn situ_beta(&self) -> f32 {
        self.activation_situ_beta.unwrap_or(1.0)
    }
    pub fn situ_activation(&self) -> SwitchGluActivation {
        SwitchGluActivation::SiTU {
            beta: self.situ_beta(),
            linear_beta: self.activation_situ_linear_beta,
        }
    }
    pub fn use_attn_residuals(&self) -> bool {
        self.attn_res_block_size.is_some()
    }
}

/// Top-level `config.json` of a Kimi K3 checkpoint. `vision_config` is
/// carried as opaque JSON: the text backbone never reads it, and #1342 owns
/// the vision tower.
#[derive(Debug, Clone, Deserialize)]
pub struct KimiK3Config {
    pub model_type: String,
    pub text_config: KimiK3TextConfig,
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token_id: Option<i64>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token_id: Option<i64>,
    #[serde(default)]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub media_placeholder_token_id: Option<i64>,
}

impl KimiK3Config {
    /// Parse and validate a top-level `config.json`.
    pub fn from_json_str(config_str: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(&crate::models::sanitize_config_json(config_str))
            .map_err(|e| format!("Failed to parse kimi_k3 config.json: {e}"))?;
        config.text_config.validate()?;
        Ok(config)
    }

    /// Stop tokens from the top-level `eos_token_id` (163586 on the published
    /// config), falling back to the text config's.
    pub fn eos_token_ids(&self) -> Vec<i32> {
        let top = super::parse_optional_eos_token_ids(&self.eos_token_id);
        if !top.is_empty() {
            return top;
        }
        super::parse_optional_eos_token_ids(&self.text_config.eos_token_id)
    }
}

// Caches.

/// Recurrent state of one KDA layer: the fused conv window (`[B, K-1, 3P]`
/// in the activation dtype) and the float32 SSM state (`[B, H, Dv, Dk]`).
pub struct KimiK3DeltaCache {
    pub conv: Option<UniquePtr<MlxArray>>,
    pub ssm: Option<UniquePtr<MlxArray>>,
    pub offset: i32,
}

impl KimiK3DeltaCache {
    pub fn new() -> Self {
        Self {
            conv: None,
            ssm: None,
            offset: 0,
        }
    }

    pub fn advance(&mut self, step: i32) {
        self.offset += step;
    }
}

impl Default for KimiK3DeltaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-layer cache: recurrent state for KDA layers, an MLA latent pair
/// (`kv_latent`, `k_pe`) in a plain `KVCache` for the attention layers.
pub enum KimiK3LayerCache {
    Delta(KimiK3DeltaCache),
    Attn(KVCache),
}

impl KimiK3LayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            KimiK3LayerCache::Delta(d) => d.offset,
            KimiK3LayerCache::Attn(kv) => kv.offset,
        }
    }
}

/// One cache per layer: KDA state for a linear layer, and for an MLA layer a
/// latent-pair `KVCache` in the table's mode for that layer index (fp16 when
/// no table was injected). The table is indexed by layer, so a KDA layer's
/// entry is simply unused (#3162).
fn make_layer_caches(
    layers: &[KimiK3DecoderLayer],
    modes: &KvCacheLayerModes,
) -> Vec<KimiK3LayerCache> {
    layers
        .iter()
        .enumerate()
        .map(|(idx, layer)| {
            if layer.is_linear {
                KimiK3LayerCache::Delta(KimiK3DeltaCache::new())
            } else {
                KimiK3LayerCache::Attn(KVCache::new_with_mode(
                    super::mla_batched::latent_pair_cache_mode(modes.mode_for_layer(idx)),
                ))
            }
        })
        .collect()
}

// Attention Residuals.

/// The frozen residual states of the current forward call, one entry per
/// block boundary crossed so far, with their float32 inverse RMS
/// precomputed once at push time.
///
/// The blocks are per-token rows (`[B, T, D]`), so a decode step's blocks are
/// computed from that step's own hidden state at the block-boundary layers,
/// exactly as in the reference forward, and nothing is carried across calls:
/// the list is rebuilt from the embeddings on every `forward`. Attention
/// Residuals mix a token only with its own frozen states, never with other
/// positions, which is why no cache entry exists for them.
pub(crate) struct ResidualBlocks {
    raw: Vec<UniquePtr<MlxArray>>,
    inv_rms: Vec<UniquePtr<MlxArray>>,
}

impl ResidualBlocks {
    pub(crate) fn new() -> Self {
        Self {
            raw: Vec::new(),
            inv_rms: Vec::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.raw.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Freeze `x` as the next block.
    pub(crate) fn push(&mut self, x: &MlxArray, eps: f32) {
        self.inv_rms.push(inv_rms_f32(x, eps));
        self.raw.push(mlxcel_core::copy(x));
    }
}

/// `rsqrt(mean(x^2, -1) + eps)` in float32, shape `[.., 1]`.
fn inv_rms_f32(x: &MlxArray, eps: f32) -> UniquePtr<MlxArray> {
    let xf = mlxcel_core::astype(x, dtype::FLOAT32);
    let ms = mlxcel_core::mean_axis(&mlxcel_core::square(&xf), -1, true);
    let eps_arr = mlxcel_core::full_f32(&[1], eps, dtype::FLOAT32);
    mlxcel_core::rsqrt(&mlxcel_core::add(&ms, &eps_arr))
}

/// Attention Residuals mix of the frozen `blocks` and the current `partial`
/// (`[B, T, D]`), with the effective score weight `w_eff` (`[D, 1]` float32,
/// see [`load_attn_res_weight`]).
///
/// ```text
/// logit_k = (raw_k.f32 @ w_eff) * inv_rms_k          for every stored block
/// logit_p = (partial.f32 @ w_eff) * rsqrt(mean(partial^2) + eps)
/// p = softmax([logit_0, .., logit_{K-1}, logit_p])
/// out = (sum_k p_k * raw_k + p_p * partial).astype(partial.dtype)
/// ```
///
/// Returns `partial` unchanged when no block is stored yet. Logits, softmax
/// and the weighted sum run in float32 and only the result is cast back, as
/// `_apply_attn_res` does in the reference.
pub(crate) fn attn_res_mix(
    blocks: &ResidualBlocks,
    partial: &MlxArray,
    w_eff: &MlxArray,
    eps: f32,
) -> UniquePtr<MlxArray> {
    if blocks.is_empty() {
        return mlxcel_core::copy(partial);
    }
    let out_dtype = mlxcel_core::array_dtype(partial);
    let n = blocks.len();

    // Every block enters `matmul` and `multiply` in its stored dtype rather
    // than through a float32 array this function holds. MLX promotes a
    // half-precision operand against the float32 `w_eff` (and against the
    // float32 probability column below) inside the op, so the arithmetic is
    // identical, but the promoted copy is then an op-local temporary MLX
    // frees as soon as that one op is done. A promotion shared between the
    // logit matmul and the weighted term would instead be a graph node with
    // two consumers, and every consumer of the softmax runs after every
    // logit, so all of them would have to stay resident from the first loop
    // until the fold: at D = 7168 with a full 12-layer window that is the
    // whole residual window of a 4096-token prefill live in float32 at once,
    // about 0.9 GB, which is the allocation this mix exists to avoid.
    let mut logits: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(n + 1);
    for (raw, inv_rms) in blocks.raw.iter().zip(blocks.inv_rms.iter()) {
        logits.push(mlxcel_core::multiply(
            &mlxcel_core::matmul(raw, w_eff),
            inv_rms,
        ));
    }
    let inv_p = inv_rms_f32(partial, eps);
    logits.push(mlxcel_core::multiply(
        &mlxcel_core::matmul(partial, w_eff),
        &inv_p,
    ));

    // [B, T, 1] x (n + 1) -> [B, T, n + 1, 1] -> [B, T, n + 1]
    let logits = mlxcel_core::squeeze_axis(&stack_arrays(&logits, -2), -1);
    let probs = mlxcel_core::softmax(&logits, -1);

    // Fold the weighted sum one term at a time. Stacking the values into
    // [B, T, n + 1, D] and folding with a single matmul is the same
    // arithmetic up to summation order, but it allocates a contiguous float32
    // copy of every stored block on top of the blocks themselves: at D = 7168
    // with a full 12-layer window that is about 0.9 GB of transient for a
    // 4096-token prefill, and it grows with the block count. The per-term form
    // broadcasts one [B, T, 1] probability column against one [B, T, D] block,
    // so only the running accumulator and the current term are resident.
    let probs_shape = mlxcel_core::array_shape(&probs);
    let last = probs_shape.len() - 1;
    let mut mixed: Option<UniquePtr<MlxArray>> = None;
    for i in 0..=n {
        let mut start = vec![0i32; probs_shape.len()];
        let mut stop = probs_shape.clone();
        start[last] = i as i32;
        stop[last] = i as i32 + 1;
        let weight = mlxcel_core::slice(&probs, &start, &stop);
        let value: &MlxArray = match blocks.raw.get(i) {
            Some(raw) => raw,
            None => partial,
        };
        let term = mlxcel_core::multiply(value, &weight);
        mixed = Some(match mixed {
            Some(acc) => mlxcel_core::add(&acc, &term),
            None => term,
        });
    }
    let mixed = mixed.expect("attn_res_mix: at least the partial term is always present");
    if out_dtype == dtype::FLOAT32 {
        mixed
    } else {
        mlxcel_core::astype(&mixed, out_dtype)
    }
}

/// `w_eff = res_norm.weight.f32 * res_proj.weight.reshape(D)` as a `[D, 1]`
/// float32 column, precomputed once at load so the mix is one matmul per
/// stored block.
///
/// Both tensors are cross-checked against `hidden_size` first. Neither MLX
/// call below reports anything the caller can catch: a norm and a projection
/// of different widths abort the process inside `multiply` here, and a pair
/// that agrees with each other but not with `hidden_size` survives load and
/// aborts inside [`attn_res_mix`]'s `matmul` on the first forward pass, with
/// no key to name. Both are checkpoint data (a partially converted export, a
/// hand-edited `text_config`, a checkpoint paired with the wrong config), so
/// they are named here instead.
fn load_attn_res_weight(
    weights: &WeightMap,
    proj_key: &str,
    norm_key: &str,
    hidden_size: usize,
) -> Result<UniquePtr<MlxArray>, String> {
    check_numel(weights, proj_key, hidden_size, "hidden_size")?;
    check_numel(weights, norm_key, hidden_size, "hidden_size")?;
    let proj = weights
        .get(proj_key)
        .ok_or_else(|| format!("Missing attention-residual projection: {proj_key}"))?;
    let norm = weights
        .get(norm_key)
        .ok_or_else(|| format!("Missing attention-residual norm: {norm_key}"))?;
    let d: i32 = mlxcel_core::array_shape(proj).iter().product();
    let proj = mlxcel_core::astype(&mlxcel_core::reshape(proj, &[d]), dtype::FLOAT32);
    let norm = mlxcel_core::astype(norm, dtype::FLOAT32);
    let w = mlxcel_core::reshape(&mlxcel_core::multiply(&norm, &proj), &[d, 1]);
    mlxcel_core::eval(&w);
    Ok(w)
}

/// The activation dtype the decoder runs in, read from the embedding table
/// (its `.scales` when the table is quantized). Float32 side tensors that
/// enter half-precision ops (the conv weight) are cast to it at load so the
/// residual stream keeps one dtype (see `docs/code-guidelines.md`, "One
/// Checkpoint, One Dtype").
fn activation_dtype(weights: &WeightMap) -> i32 {
    let table = weights
        .get("model.embed_tokens.scales")
        .or_else(|| weights.get("model.embed_tokens.weight"));
    match table.map(|w| mlxcel_core::array_dtype(w)) {
        Some(d) if d == dtype::FLOAT16 || d == dtype::BFLOAT16 || d == dtype::FLOAT32 => d,
        _ => dtype::BFLOAT16,
    }
}

fn cast_to(x: &MlxArray, target: i32) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(x) == target {
        mlxcel_core::copy(x)
    } else {
        mlxcel_core::astype(x, target)
    }
}

fn take_weight(weights: &WeightMap, key: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Missing weight: {key}"))
}

/// Cross-check one checkpoint tensor axis against the config value that
/// indexes it.
///
/// Nothing else in the load path compares the two: the projections take their
/// shapes from the checkpoint while the forward pass slices and reshapes with
/// the config's head counts, ranks and expert count. When a config is edited
/// (a layer-truncated debug copy, a hand-written `text_config`) or paired with
/// the wrong checkpoint, the disagreement surfaces either as an MLX abort in
/// the middle of a forward pass, with no key to name, or -- when the
/// mismatched axis still broadcasts -- as fluent nonsense. Checking at load
/// turns both into a message naming the tensor and the field.
///
/// A missing key is not an error here; the loader that needs it reports it.
/// Quantized planes keep out-features on axis 0, so axis-0 checks hold for
/// packed weights as well.
fn check_axis(
    weights: &WeightMap,
    key: &str,
    axis: usize,
    expected: usize,
    field: &str,
) -> Result<(), String> {
    let Some(w) = weights.get(key) else {
        return Ok(());
    };
    let shape = mlxcel_core::array_shape(w);
    let Some(&got) = shape.get(axis) else {
        return Err(format!(
            "{key}: shape {shape:?} has no axis {axis} to match the config's {field} ({expected})"
        ));
    };
    if got < 0 || got as usize != expected {
        return Err(format!(
            "{key}: axis {axis} is {got}, but the config's {field} is {expected} (shape {shape:?})"
        ));
    }
    Ok(())
}

/// [`check_axis`] for a tensor the config sizes as a flat vector (a norm
/// weight, a bias), whose rank the checkpoint may write as `[N]` or `[1, N]`.
fn check_numel(weights: &WeightMap, key: &str, expected: usize, field: &str) -> Result<(), String> {
    let Some(w) = weights.get(key) else {
        return Ok(());
    };
    let shape = mlxcel_core::array_shape(w);
    let got: i64 = shape.iter().map(|&d| d as i64).product();
    if got != expected as i64 {
        return Err(format!(
            "{key}: {got} entries, but the config's {field} is {expected} (shape {shape:?})"
        ));
    }
    Ok(())
}

// KDA: KimiK3DeltaAttention.

enum DeltaGate {
    FullRank(UnifiedLinear),
    LowRank {
        g_a_proj: UnifiedLinear,
        g_b_proj: UnifiedLinear,
    },
}

/// Geometry and options of one KDA layer, for a family that borrows
/// [`KimiK3DeltaAttention`] without a [`KimiK3TextConfig`].
///
/// Used by: KimiK3 (through [`KimiK3DeltaAttention::from_weights`]),
/// Glm5Next (`glm5_next.rs`)
#[derive(Debug, Clone, Copy)]
pub(crate) struct KdaSpec {
    pub(crate) hidden_size: usize,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) kernel_size: usize,
    pub(crate) gate_lower_bound: Option<f32>,
    pub(crate) use_full_rank_gate: bool,
    /// Epsilon of `o_norm`.
    pub(crate) rms_norm_eps: f32,
    pub(crate) group_size: i32,
    pub(crate) bits: i32,
}

/// Kimi Delta Attention with the fused `qkv_proj` / `qkv_conv`, the
/// lower-bounded gate and the (full-rank) sigmoid output gate.
///
/// Forward (`P = H * D`, `K = short_conv_kernel_size`):
///
/// ```text
/// qkv = qkv_proj(x)                                  [B, T, 3P]
/// qkv, conv = short_conv(qkv, conv)                  depthwise causal conv over 3P, kernel K, silu
/// q, k, v = split(qkv, [P, 2P])  -> [B, T, H, D]
/// q = scale^2 * rms_norm(q, eps = 1e-6 / D);  k = scale * rms_norm(k, same eps)
/// a = f_b_proj(f_a_proj(x)) -> [B, T, H, D];  b = b_proj(x) -> [B, T, H]
/// beta = sigmoid(b);  g = exp(lower_bound * sigmoid(exp(A_log[h]) * (a + dt_bias[h, :])))
/// out, ssm = gated_delta(q, k, v, g, beta, ssm)
/// gate = g_proj(x) -> [B, T, H, D]   (or g_b_proj(g_a_proj(x)))
/// y = o_proj((rms_norm(out; o_norm) * sigmoid(gate)).reshape(B, T, P))
/// ```
pub(crate) struct KimiK3DeltaAttention {
    qkv_proj: UnifiedLinear,
    qkv_conv: ShortConv1d,
    /// `[1, K, 3P]` time-major copy of the conv weight for the `T == 1` step.
    conv_decode_weight: UniquePtr<MlxArray>,
    f_a_proj: UnifiedLinear,
    f_b_proj: UnifiedLinear,
    b_proj: UnifiedLinear,
    gate: DeltaGate,
    /// `[H, 1]` float32.
    a_log: UniquePtr<MlxArray>,
    /// `[H, D]` float32.
    dt_bias: UniquePtr<MlxArray>,
    o_norm: RMSNorm,
    o_proj: UnifiedLinear,

    num_heads: i32,
    head_dim: i32,
    projection_dim: i32,
    kernel_size: i32,
    scale: f32,
    gate_lower_bound: Option<f32>,
}

impl KimiK3DeltaAttention {
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KimiK3DeltaCache,
    ) -> UniquePtr<MlxArray> {
        let (q, k, v, conv_state) = self.qkv_stage(x, cache.conv.as_deref());
        cache.conv = Some(conv_state);
        self.finish(x, &q, &k, &v, cache)
    }

    /// Fused projection + short conv, split into per-head q / k / v.
    ///
    /// Returns `(q, k, v, new_conv_state)` with q / k / v as `[B, T, H, D]`.
    pub(crate) fn qkv_stage(
        &self,
        x: &MlxArray,
        conv_state: Option<&MlxArray>,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let t = shape[1];
        let p = self.projection_dim;

        let qkv = self.qkv_proj.forward(x);
        let (qkv, new_state) = if t == 1 {
            self.conv_decode_step(&qkv, conv_state, b)
        } else {
            self.qkv_conv.forward(&qkv, conv_state, None)
        };

        let q = mlxcel_core::slice(&qkv, &[0, 0, 0], &[b, t, p]);
        let k = mlxcel_core::slice(&qkv, &[0, 0, p], &[b, t, 2 * p]);
        let v = mlxcel_core::slice(&qkv, &[0, 0, 2 * p], &[b, t, 3 * p]);
        let per_head = [b, t, self.num_heads, self.head_dim];
        (
            mlxcel_core::reshape(&q, &per_head),
            mlxcel_core::reshape(&k, &per_head),
            mlxcel_core::reshape(&v, &per_head),
            new_state,
        )
    }

    /// Single-token step of the fused short conv as a broadcast weighted sum
    /// (`src/models/conv_decode.rs`) instead of a length-1 `conv1d`.
    fn conv_decode_step(
        &self,
        qkv: &MlxArray,
        conv_state: Option<&MlxArray>,
        b: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let in_dtype = mlxcel_core::array_dtype(qkv);
        let channels = 3 * self.projection_dim;
        let state = match conv_state {
            Some(s) => mlxcel_core::copy(s),
            None => mlxcel_core::zeros(&[b, self.kernel_size - 1, channels], in_dtype),
        };
        // [B, K, 3P]: the previous K-1 inputs and the new one.
        let padded = mlxcel_core::concatenate(&state, qkv, 1);
        let out = silu(&short_conv_decode_step(
            &padded,
            &self.conv_decode_weight,
            in_dtype,
        ));
        (
            out,
            mlxcel_core::utils::materialized_state_tail(&padded, self.kernel_size - 1),
        )
    }

    /// Everything after the conv: q/k norm, gate, recurrence, output gate,
    /// `o_proj`. Advances `cache` by the token count.
    pub(crate) fn finish(
        &self,
        x: &MlxArray,
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        cache: &mut KimiK3DeltaCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let t = shape[1];
        let x_dtype = mlxcel_core::array_dtype(x);

        // scale * l2norm(q) and l2norm(k), the reference's FLA in-kernel
        // l2norm (`use_qk_l2norm_in_kernel=True`), shared with Kimi Linear,
        // Qwen3-Next and Qwen 3.5 through `normalize_qk`.
        let (q, k) = normalize_qk(q, k, self.scale, QK_L2NORM_EPS);

        let a = self.f_b_proj.forward(&self.f_a_proj.forward(x));
        let a = mlxcel_core::reshape(&a, &[b, t, self.num_heads, self.head_dim]);
        let b_logits = mlxcel_core::reshape(&self.b_proj.forward(x), &[b, t, self.num_heads]);

        let (out, new_ssm) = gated_delta_update_with_lower_bound(
            &q,
            &k,
            v,
            &a,
            &b_logits,
            &self.a_log,
            &self.dt_bias,
            cache.ssm.as_deref(),
            None,
            self.gate_lower_bound,
        );
        cache.ssm = Some(new_ssm);
        cache.advance(t);

        // o_norm(out) * sigmoid(gate): `FusedRMSNormGated(head_dim, eps,
        // activation='sigmoid')` in the reference. The product runs in float32
        // (the float32 `o_norm.weight` already promotes the norm output) and
        // is cast back to the activation dtype once.
        let gate = match &self.gate {
            DeltaGate::FullRank(g_proj) => g_proj.forward(x),
            DeltaGate::LowRank { g_a_proj, g_b_proj } => g_b_proj.forward(&g_a_proj.forward(x)),
        };
        let gate = mlxcel_core::reshape(&gate, &[b, t, self.num_heads, self.head_dim]);
        let out = mlxcel_core::reshape(&out, &[b, t, self.num_heads, self.head_dim]);
        let normed = mlxcel_core::astype(&self.o_norm.forward(&out), dtype::FLOAT32);
        let gate_sig = mlxcel_core::sigmoid(&mlxcel_core::astype(&gate, dtype::FLOAT32));
        let gated = mlxcel_core::multiply(&normed, &gate_sig);
        let gated = cast_to(&gated, x_dtype);
        let gated = mlxcel_core::reshape(&gated, &[b, t, self.projection_dim]);

        self.o_proj.forward(&gated)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &KimiK3TextConfig,
        prefix: &str,
        act_dtype: i32,
    ) -> Result<Self, String> {
        let spec = KdaSpec {
            hidden_size: config.hidden_size,
            num_heads: config.delta_num_heads(),
            head_dim: config.delta_head_dim(),
            kernel_size: config.linear_attn_config.short_conv_kernel_size,
            gate_lower_bound: config.linear_attn_config.gate_lower_bound,
            use_full_rank_gate: config.linear_attn_config.use_full_rank_gate,
            rms_norm_eps: config.rms_norm_eps,
            group_size: config.group_size(),
            bits: config.bits(),
        };
        Self::from_spec(weights, &spec, prefix, act_dtype)
    }

    /// Build a KDA layer from an explicit [`KdaSpec`], for a family that
    /// borrows this layer without a [`KimiK3TextConfig`].
    ///
    /// Used by: KimiK3 (through [`Self::from_weights`]), Glm5Next
    /// (`glm5_next.rs`)
    pub(crate) fn from_spec(
        weights: &WeightMap,
        spec: &KdaSpec,
        prefix: &str,
        act_dtype: i32,
    ) -> Result<Self, String> {
        let gs = spec.group_size;
        let bits = spec.bits;
        let num_heads = spec.num_heads;
        let head_dim = spec.head_dim;
        let projection_dim = num_heads * head_dim;
        let kernel_size = spec.kernel_size;

        let qkv_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.qkv_proj"), gs, bits)?;

        check_axis(
            weights,
            &format!("{prefix}.qkv_proj.weight"),
            0,
            3 * projection_dim,
            "linear_attn_config num_heads * head_dim * 3",
        )?;
        check_axis(
            weights,
            &format!("{prefix}.f_b_proj.weight"),
            0,
            projection_dim,
            "linear_attn_config num_heads * head_dim",
        )?;
        check_axis(
            weights,
            &format!("{prefix}.b_proj.weight"),
            0,
            num_heads,
            "linear_attn_config.num_heads",
        )?;
        check_numel(
            weights,
            &format!("{prefix}.o_norm.weight"),
            head_dim,
            "linear_attn_config.head_dim",
        )?;
        // The gate is reshaped to `[B, T, num_heads, head_dim]` in `forward`,
        // and `reshape` throws inside MLX on a width that is not
        // `num_heads * head_dim`. An MLX exception crossing the cxx bridge is
        // an uncatchable abort, so the width is named here instead.
        let gate_out_key = if spec.use_full_rank_gate {
            format!("{prefix}.g_proj.weight")
        } else {
            format!("{prefix}.g_b_proj.weight")
        };
        check_axis(
            weights,
            &gate_out_key,
            0,
            projection_dim,
            "linear_attn_config num_heads * head_dim",
        )?;
        check_axis(
            weights,
            &format!("{prefix}.o_proj.weight"),
            0,
            spec.hidden_size,
            "hidden_size",
        )?;

        // `[3P, K, 1]` after sanitize. The checkpoint stores it float32; cast to
        // the activation dtype so `conv1d` does not promote the q/k/v stream.
        let conv_key = format!("{prefix}.qkv_conv.conv.weight");
        let conv_weight = take_weight(weights, &conv_key)?;
        let conv_shape = mlxcel_core::array_shape(&conv_weight);
        let expected = [3 * projection_dim as i32, kernel_size as i32, 1];
        if conv_shape != expected {
            return Err(format!(
                "{conv_key}: expected shape {expected:?} (fused q/k/v channels, kernel, 1), got \
                 {conv_shape:?}"
            ));
        }
        let conv_weight = cast_to(&conv_weight, act_dtype);
        let conv_decode_weight = build_conv_decode_weight(&conv_weight);
        let qkv_conv = ShortConv1d::new(conv_weight, kernel_size, 3 * projection_dim);

        let f_a_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.f_a_proj"), gs, bits)?;
        let f_b_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.f_b_proj"), gs, bits)?;
        let b_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.b_proj"), gs, bits)?;

        let gate = if spec.use_full_rank_gate {
            DeltaGate::FullRank(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.g_proj"),
                gs,
                bits,
            )?)
        } else {
            DeltaGate::LowRank {
                g_a_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.g_a_proj"),
                    gs,
                    bits,
                )?,
                g_b_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.g_b_proj"),
                    gs,
                    bits,
                )?,
            }
        };

        let a_log_key = format!("{prefix}.A_log");
        let a_log = take_weight(weights, &a_log_key)?;
        let a_log_len: i32 = mlxcel_core::array_shape(&a_log).iter().product();
        if a_log_len < num_heads as i32 {
            return Err(format!(
                "{a_log_key}: {a_log_len} entries for {num_heads} heads"
            ));
        }
        let a_log = mlxcel_core::reshape(&a_log, &[a_log_len]);
        let a_log = mlxcel_core::slice(&a_log, &[0], &[num_heads as i32]);
        let a_log = mlxcel_core::astype(&a_log, dtype::FLOAT32);
        let a_log = mlxcel_core::reshape(&a_log, &[num_heads as i32, 1]);

        let dt_key = format!("{prefix}.dt_bias");
        let dt_bias = take_weight(weights, &dt_key)?;
        let dt_len: i32 = mlxcel_core::array_shape(&dt_bias).iter().product();
        if dt_len != projection_dim as i32 {
            return Err(format!(
                "{dt_key}: {dt_len} entries, expected num_heads * head_dim = {projection_dim}"
            ));
        }
        let dt_bias = mlxcel_core::astype(&dt_bias, dtype::FLOAT32);
        let dt_bias = mlxcel_core::reshape(&dt_bias, &[num_heads as i32, head_dim as i32]);

        let o_norm_weight = take_weight(weights, &format!("{prefix}.o_norm.weight"))?;
        let o_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.o_proj"), gs, bits)?;

        Ok(Self {
            qkv_proj,
            qkv_conv,
            conv_decode_weight,
            f_a_proj,
            f_b_proj,
            b_proj,
            gate,
            a_log,
            dt_bias,
            o_norm: RMSNorm::new(o_norm_weight, spec.rms_norm_eps),
            o_proj,
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            projection_dim: projection_dim as i32,
            kernel_size: kernel_size as i32,
            scale: (head_dim as f32).powf(-0.5),
            gate_lower_bound: spec.gate_lower_bound,
        })
    }
}

// MLA: KimiK3MLAAttention.

enum QueryProjection {
    Plain(UnifiedLinear),
    LoRA {
        q_a_proj: UnifiedLinear,
        q_a_layernorm: RMSNorm,
        q_b_proj: UnifiedLinear,
    },
}

/// NoPE Multi-head Latent Attention with q-LoRA and a sigmoid output gate.
///
/// Identical to Kimi Linear's absorbed MLA (`embed_q` / `unembed_out` derived
/// from `kv_b_proj` at sanitize time, the `(kv_latent, k_pe)` pair in the
/// `KVCache`) plus `q = q_b_proj(rms_norm(q_a_proj(x)))` and
/// `o = o * sigmoid(g_proj(x))` before `o_proj`. No rotation touches `q_pe`
/// or `k_pe` (`mla_use_nope`).
pub(crate) struct KimiK3MLAAttention {
    q_proj: QueryProjection,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    g_proj: Option<UnifiedLinear>,
    o_proj: UnifiedLinear,

    num_heads: i32,
    qk_nope_head_dim: i32,
    qk_rope_head_dim: i32,
    q_head_dim: i32,
    kv_lora_rank: i32,
    /// Value width, read off the config. Only the absorption cost model needs
    /// it; the projection shapes already carry it.
    v_head_dim: i32,
    scale: f32,
    /// Family key for the latent-cache helpers' warnings and their
    /// `QUANTIZED_LATENT_FAMILIES` gate: `kimi_k3`, or the borrowing family.
    family: &'static str,
}

/// Geometry and options of one gated q-LoRA NoPE MLA layer, for a family
/// that borrows [`KimiK3MLAAttention`] without a [`KimiK3TextConfig`].
///
/// Used by: KimiK3 (through [`KimiK3MLAAttention::from_weights`]), Raon1Mini,
/// Raon1Nano
#[derive(Debug, Clone, Copy)]
pub(crate) struct NopeMlaSpec {
    pub(crate) hidden_size: usize,
    pub(crate) num_heads: usize,
    pub(crate) q_lora_rank: Option<usize>,
    pub(crate) kv_lora_rank: usize,
    pub(crate) qk_nope_head_dim: usize,
    pub(crate) qk_rope_head_dim: usize,
    pub(crate) v_head_dim: usize,
    pub(crate) use_output_gate: bool,
    /// Epsilon of `q_a_layernorm` / `kv_a_layernorm`.
    pub(crate) latent_norm_eps: f32,
    pub(crate) group_size: i32,
    pub(crate) bits: i32,
    pub(crate) family: &'static str,
}

impl KimiK3MLAAttention {
    /// Each linear's input width against `spec` (issue #3457): `q_a_proj` /
    /// `q_proj`, `kv_a_proj_with_mqa` and `g_proj` take `hidden_size`,
    /// `q_b_proj` takes `q_lora_rank`, `o_proj` takes
    /// `num_attention_heads * v_head_dim`. `embed_q` / `unembed_out` are
    /// derived from `kv_b_proj` at sanitize and are not checked here.
    ///
    /// Used by: Raon1Mini, Raon1Nano (`raon1_mini.rs`); Kimi K3 does not call
    /// it yet
    pub(crate) fn check_input_widths(
        &self,
        spec: &NopeMlaSpec,
        prefix: &str,
    ) -> Result<(), String> {
        let hidden = spec.hidden_size;
        match &self.q_proj {
            QueryProjection::Plain(q_proj) => {
                q_proj.check_input_width(&format!("{prefix}.q_proj"), hidden)?;
            }
            QueryProjection::LoRA {
                q_a_proj, q_b_proj, ..
            } => {
                q_a_proj.check_input_width(&format!("{prefix}.q_a_proj"), hidden)?;
                let rank = spec.q_lora_rank.unwrap_or_default();
                q_b_proj.check_input_width(&format!("{prefix}.q_b_proj"), rank)?;
            }
        }
        self.kv_a_proj_with_mqa
            .check_input_width(&format!("{prefix}.kv_a_proj_with_mqa"), hidden)?;
        if let Some(g_proj) = &self.g_proj {
            g_proj.check_input_width(&format!("{prefix}.g_proj"), hidden)?;
        }
        self.o_proj.check_input_width(
            &format!("{prefix}.o_proj"),
            spec.num_heads * spec.v_head_dim,
        )
    }

    /// The layer's MLA shape, for the latent cache view.
    fn geometry(&self) -> mlxcel_core::mla::MlaGeometry {
        super::mla_batched::mla_geometry(
            self.num_heads,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        )
    }

    /// One decode token per row (`x` `[B, 1, hidden]`) against each row's
    /// own latent cache, which may differ in length.
    ///
    /// Used by: KimiK3 (`forward_batched_attention`), Raon1Mini and Raon1Nano
    /// (native batched decode, `raon1_mini_lm.rs`)
    pub(crate) fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let b = mlxcel_core::array_shape(x)[0];
        let q = match &self.q_proj {
            QueryProjection::Plain(q_proj) => q_proj.forward(x),
            QueryProjection::LoRA {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
            } => q_b_proj.forward(&q_a_layernorm.forward(&q_a_proj.forward(x))),
        };
        let q = mlxcel_core::reshape(&q, &[b, 1, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let q_nope = mlxcel_core::slice(
            &q,
            &[0, 0, 0, 0],
            &[b, self.num_heads, 1, self.qk_nope_head_dim],
        );
        let q_pe = mlxcel_core::slice(
            &q,
            &[0, 0, 0, self.qk_nope_head_dim],
            &[b, self.num_heads, 1, self.q_head_dim],
        );
        let q_latent = self.embed_q.forward(&q_nope, true);

        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);
        let compressed = mlxcel_core::slice(&compressed_kv, &[0, 0, 0], &[b, 1, self.kv_lora_rank]);
        let k_pe = mlxcel_core::slice(
            &compressed_kv,
            &[0, 0, self.kv_lora_rank],
            &[b, 1, self.kv_lora_rank + self.qk_rope_head_dim],
        );
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, 1, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);
        let kv_latent = mlxcel_core::expand_dims(&self.kv_a_layernorm.forward(&compressed), 1);
        let output = super::mla_batched::mla_latent_decode_rows(
            self.family,
            true,
            self.geometry(),
            &q_latent,
            &q_pe,
            &kv_latent,
            &k_pe,
            caches,
            self.scale,
            None,
        );
        let output = self.unembed_out.forward(&output, true);
        self.project_output(x, &output, b, 1)
    }

    /// MLA self-attention over `x` `[B, L, hidden]`.
    ///
    /// `mask == None` is causal for a multi-token step (MLX's causal mode over
    /// the live window) and unmasked for a single query; `Some` is an additive
    /// mask broadcastable to `[B, H, L, S]`, applied as given.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = match &self.q_proj {
            QueryProjection::Plain(q_proj) => q_proj.forward(x),
            QueryProjection::LoRA {
                q_a_proj,
                q_a_layernorm,
                q_b_proj,
            } => q_b_proj.forward(&q_a_layernorm.forward(&q_a_proj.forward(x))),
        };
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]); // [B, H, L, q_head_dim]
        let q_nope = mlxcel_core::slice(
            &q,
            &[0, 0, 0, 0],
            &[b, self.num_heads, l, self.qk_nope_head_dim],
        );
        let q_pe = mlxcel_core::slice(
            &q,
            &[0, 0, 0, self.qk_nope_head_dim],
            &[b, self.num_heads, l, self.q_head_dim],
        );

        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);
        let compressed = mlxcel_core::slice(&compressed_kv, &[0, 0, 0], &[b, l, self.kv_lora_rank]);
        let k_pe = mlxcel_core::slice(
            &compressed_kv,
            &[0, 0, self.kv_lora_rank],
            &[b, l, self.kv_lora_rank + self.qk_rope_head_dim],
        );
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]); // [B, 1, L, rope]
        let kv_latent = mlxcel_core::expand_dims(&self.kv_a_layernorm.forward(&compressed), 1); // [B, 1, L, rank]

        // An `int8` cache stores the latent as the affine group-64 triple and
        // hands back a quantized window; the fresh chunk is quantized before
        // this step reads it, so a prefill reads what later decode steps read
        // (#3162). An fp16 cache is updated exactly as before.
        let window = super::mla_batched::store_latent_step(
            cache,
            self.geometry(),
            kv_latent,
            k_pe,
            self.family,
            true,
        );

        // Cost-model gate (issue #2408): one query is always absorbed, and a
        // multi-token step behind a long enough cache can be cheaper absorbed
        // than up-projecting the whole window. A cold prefill stays on the
        // materializing side. Computed once so nothing below gates on `l`.
        let absorbed = mlxcel_core::mla::use_absorbed_mla(
            l as usize,
            cache.seq_len() as usize,
            self.kv_lora_rank as usize,
            self.qk_nope_head_dim as usize,
            self.v_head_dim as usize,
        );

        // A quantized window's one absorbed query goes to
        // `quantized_absorbed_attention`: the fused kernel's quantized
        // variant where it applies (Metal, unmasked, up to
        // `FUSED_DECODE_QUANTIZED_MAX_KEYS` keys, #3156; records
        // `AbsorbedFused`), the #3155 composed decode otherwise (records
        // `AbsorbedComposed`). The additive mask is cast to the score dtype
        // and added to the rope-score term where the dense code adds it. Every
        // other step over a quantized window dequantizes it once and runs the
        // fp16 code below.
        let (cached_latent, cached_k_pe) = match window {
            mlxcel_core::mla::LatentWindow::Quantized {
                ckv_q,
                scales,
                biases,
                kpe,
                bits,
                group_size,
            } if absorbed && l == 1 => {
                let q_lat = self.embed_q.forward(&q_nope, true);
                let mask = mask.map(|m| cast_to(m, mlxcel_core::array_dtype(&q_pe)));
                let output = mlxcel_core::mla::quantized_absorbed_attention(
                    &q_lat,
                    &q_pe,
                    &ckv_q,
                    &scales,
                    &biases,
                    &kpe,
                    bits,
                    group_size,
                    self.scale,
                    mask.as_deref(),
                );
                let output = self.unembed_out.forward(&output, true);
                return self.project_output(x, &output, b, l);
            }
            window => super::mla_batched::dense_latent_in(window, mlxcel_core::array_dtype(&q_pe)),
        };
        mlxcel_core::mla::stats::record(if absorbed {
            if l == 1 {
                mlxcel_core::mla::MlaDecodePath::AbsorbedComposed
            } else {
                mlxcel_core::mla::MlaDecodePath::AbsorbedPrefill
            }
        } else {
            mlxcel_core::mla::MlaDecodePath::Decompressed
        });

        if l > 1 {
            // Multi-token step (issue #3099): fold the rope half into the SDPA
            // head dim, `[q_nope | q_pe] . [k | k_pe]`, through
            // `rope_folded_attention` instead of materializing the
            // `[B, H, L, S]` nope, rope, summed and softmax score tensors by
            // hand. A maskless step is causal over the live window
            // `update_and_fetch` returned, through MLX's bottom-right aligned
            // causal mode; a caller mask is applied as given.
            debug_assert_eq!(
                mlxcel_core::array_shape(&cached_latent)[2],
                cache.seq_len(),
                "causal mode needs the live window to end at this step"
            );
            let folded_mask = match mask {
                Some(m) => mlxcel_core::mla::FoldedMask::Array(m),
                None => mlxcel_core::mla::FoldedMask::Causal,
            };
            let output = if absorbed {
                // Absorbed: Q in latent space, the latent is K and V.
                let q_lat = self.embed_q.forward(&q_nope, true);
                let attn = mlxcel_core::mla::rope_folded_attention(
                    &q_lat,
                    &q_pe,
                    &cached_latent,
                    &cached_k_pe,
                    &cached_latent,
                    self.scale,
                    folded_mask,
                );
                self.unembed_out.forward(&attn, true) // [B, H, L, v_head]
            } else {
                // Materialize: expand the latent to per-head k / v.
                let k = self.embed_q.forward(&cached_latent, false); // [B, H, S, nope]
                let v = self.unembed_out.forward(&cached_latent, true); // [B, H, S, v_head]
                mlxcel_core::mla::rope_folded_attention(
                    &q_nope,
                    &q_pe,
                    &k,
                    &cached_k_pe,
                    &v,
                    self.scale,
                    folded_mask,
                )
            };
            return self.project_output(x, &output, b, l);
        }

        // Single-token decode keeps the manual form: its score row is one
        // `[B, H, 1, S]` slice.
        // pe_scores = (q_pe * scale) @ k_pe^T -> [B, H, L, S]; the mask is
        // additive (0 / -inf) and is added in the scores dtype.
        let scale_arr = mlxcel_core::full_f32(&[1], self.scale, mlxcel_core::array_dtype(&q_pe));
        let q_pe_scaled = mlxcel_core::multiply(&q_pe, &scale_arr);
        let k_pe_t = mlxcel_core::swap_axes(&cached_k_pe, -1, -2);
        let mut pe_scores = mlxcel_core::matmul(&q_pe_scaled, &k_pe_t);
        if let Some(m) = mask {
            let m = cast_to(m, mlxcel_core::array_dtype(&pe_scores));
            pe_scores = mlxcel_core::add(&pe_scores, &m);
        }

        // MLA attention: absorbed or materializing, chosen by the cost model
        // above rather than by the query count alone.
        let output = if absorbed {
            // Absorbed: work in the latent space, q_lat = embed_q(q_nope).
            let q_lat = self.embed_q.forward(&q_nope, true);
            let q_lat = mlxcel_core::multiply(&q_lat, &scale_arr);
            let k_t = mlxcel_core::swap_axes(&cached_latent, -1, -2);
            let scores = mlxcel_core::add(&mlxcel_core::matmul(&q_lat, &k_t), &pe_scores);
            let probs = mlxcel_core::softmax(&scores, -1);
            let attn = mlxcel_core::matmul(&probs, &cached_latent);
            self.unembed_out.forward(&attn, true) // [B, H, L, v_head]
        } else {
            // Materialize: expand the latent to per-head k / v.
            let k = self.embed_q.forward(&cached_latent, false); // [B, H, S, nope]
            let v = self.unembed_out.forward(&cached_latent, true); // [B, H, S, v_head]
            let q_nope_scaled = mlxcel_core::multiply(&q_nope, &scale_arr);
            let k_t = mlxcel_core::swap_axes(&k, -1, -2);
            let scores = mlxcel_core::add(&mlxcel_core::matmul(&q_nope_scaled, &k_t), &pe_scores);
            let probs = mlxcel_core::softmax(&scores, -1);
            mlxcel_core::matmul(&probs, &v) // [B, H, L, v_head]
        };
        self.project_output(x, &output, b, l)
    }

    /// `[B, H, L, v_head]` attention output to `[B, L, hidden]`: head merge,
    /// the optional sigmoid output gate on `x`, and `o_proj`.
    fn project_output(
        &self,
        x: &MlxArray,
        output: &MlxArray,
        b: i32,
        l: i32,
    ) -> UniquePtr<MlxArray> {
        let output = mlxcel_core::transpose_axes(output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        let output = match &self.g_proj {
            Some(g_proj) => {
                let gate = mlxcel_core::sigmoid(&g_proj.forward(x));
                mlxcel_core::multiply(&output, &gate)
            }
            None => output,
        };
        self.o_proj.forward(&output)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &KimiK3TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let spec = NopeMlaSpec {
            hidden_size: config.hidden_size,
            num_heads: config.num_attention_heads,
            q_lora_rank: config.q_lora_rank,
            kv_lora_rank: config.kv_lora_rank,
            qk_nope_head_dim: config.qk_nope_head_dim,
            qk_rope_head_dim: config.qk_rope_head_dim,
            v_head_dim: config.v_head_dim,
            use_output_gate: config.mla_use_output_gate,
            latent_norm_eps: MLA_LORA_NORM_EPS,
            group_size: config.group_size(),
            bits: config.bits(),
            family: "kimi_k3",
        };
        Self::from_spec(weights, &spec, prefix)
    }

    /// Load one layer from explicit geometry.
    ///
    /// Used by: [`Self::from_weights`], Raon1Mini, Raon1Nano (`raon1_mini.rs`)
    pub(crate) fn from_spec(
        weights: &WeightMap,
        spec: &NopeMlaSpec,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = spec.group_size;
        let bits = spec.bits;
        let q_head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;

        check_axis(
            weights,
            &format!("{prefix}.kv_a_proj_with_mqa.weight"),
            0,
            spec.kv_lora_rank + spec.qk_rope_head_dim,
            "kv_lora_rank + qk_rope_head_dim",
        )?;
        check_numel(
            weights,
            &format!("{prefix}.kv_a_layernorm.weight"),
            spec.kv_lora_rank,
            "kv_lora_rank",
        )?;
        let q_out_key = if spec.q_lora_rank.is_some() {
            format!("{prefix}.q_b_proj.weight")
        } else {
            format!("{prefix}.q_proj.weight")
        };
        check_axis(
            weights,
            &q_out_key,
            0,
            spec.num_heads * q_head_dim,
            "num_attention_heads * (qk_nope_head_dim + qk_rope_head_dim)",
        )?;
        if let Some(rank) = spec.q_lora_rank {
            check_axis(
                weights,
                &format!("{prefix}.q_a_proj.weight"),
                0,
                rank,
                "q_lora_rank",
            )?;
            check_numel(
                weights,
                &format!("{prefix}.q_a_layernorm.weight"),
                rank,
                "q_lora_rank",
            )?;
        }
        if spec.use_output_gate {
            // The gate multiplies the `[B, L, num_attention_heads * v_head_dim]`
            // attention output; a width that neither matches it nor broadcasts
            // against it throws inside MLX rather than returning.
            check_axis(
                weights,
                &format!("{prefix}.g_proj.weight"),
                0,
                spec.num_heads * spec.v_head_dim,
                "num_attention_heads * v_head_dim",
            )?;
        }
        check_axis(
            weights,
            &format!("{prefix}.o_proj.weight"),
            0,
            spec.hidden_size,
            "hidden_size",
        )?;

        let q_proj = if spec.q_lora_rank.is_some() {
            let q_a_norm = take_weight(weights, &format!("{prefix}.q_a_layernorm.weight"))?;
            QueryProjection::LoRA {
                q_a_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.q_a_proj"),
                    gs,
                    bits,
                )?,
                q_a_layernorm: RMSNorm::new(q_a_norm, spec.latent_norm_eps),
                q_b_proj: UnifiedLinear::from_weights(
                    weights,
                    &format!("{prefix}.q_b_proj"),
                    gs,
                    bits,
                )?,
            }
        } else {
            QueryProjection::Plain(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_proj"),
                gs,
                bits,
            )?)
        };
        let kv_a_proj_with_mqa = UnifiedLinear::from_weights(
            weights,
            &format!("{prefix}.kv_a_proj_with_mqa"),
            gs,
            bits,
        )?;
        let kv_norm_weight = take_weight(weights, &format!("{prefix}.kv_a_layernorm.weight"))?;
        let (embed_q, unembed_out) = MultiLinear::load_mla_pair(
            weights,
            prefix,
            gs,
            bits,
            MlaPlaneDims {
                heads: spec.num_heads,
                kv_lora_rank: spec.kv_lora_rank,
                qk_nope: spec.qk_nope_head_dim,
                v_head: spec.v_head_dim,
            },
        )?;
        let g_proj = if spec.use_output_gate {
            Some(UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.g_proj"),
                gs,
                bits,
            )?)
        } else {
            None
        };
        let o_proj = UnifiedLinear::from_weights(weights, &format!("{prefix}.o_proj"), gs, bits)?;

        Ok(Self {
            q_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm: RMSNorm::new(kv_norm_weight, spec.latent_norm_eps),
            embed_q,
            unembed_out,
            g_proj,
            o_proj,
            num_heads: spec.num_heads as i32,
            qk_nope_head_dim: spec.qk_nope_head_dim as i32,
            qk_rope_head_dim: spec.qk_rope_head_dim as i32,
            q_head_dim: q_head_dim as i32,
            kv_lora_rank: spec.kv_lora_rank as i32,
            v_head_dim: spec.v_head_dim as i32,
            scale: (q_head_dim as f32).powf(-0.5),
            family: spec.family,
        })
    }
}

// MLP and MoE.

/// Dense SiTU MLP: `down_proj(situ(up_proj(h), gate_proj(h)))`.
pub(crate) struct KimiK3MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
    beta: f32,
    linear_beta: Option<f32>,
}

impl KimiK3MLP {
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = situ_activation(&gate, &up, self.beta, self.linear_beta);
        self.down_proj.forward(&activated)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &KimiK3TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.gate_proj"),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(weights, &format!("{prefix}.up_proj"), gs, bits)?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.down_proj"),
                gs,
                bits,
            )?,
            beta: config.situ_beta(),
            linear_beta: config.activation_situ_linear_beta,
        })
    }
}

/// Quantization triple of the stacked expert planes under `{prefix}`.
///
/// The published checkpoint ships compressed-tensors `mxfp4-pack-quantized`
/// experts, which sanitize turns into MLX's mxfp4 layout: uint32 packed codes
/// with uint8 E8M0 block scales and no biases. A uint8 scales plane is that
/// layout's signature, and MLX's mxfp4 is fixed at `(group_size 32, bits 4)`.
/// Any other scales dtype is an MLX conversion and follows the config's pair
/// with the mode inferred from the biases plane; no scales means dense
/// experts, where the mode is inert.
fn expert_quantization(
    weights: &WeightMap,
    prefix: &str,
    config: &KimiK3TextConfig,
) -> (i32, i32, &'static str) {
    let gs = config.group_size();
    let bits = config.bits();
    match weights.get(&format!("{prefix}.gate_proj.scales")) {
        None => (gs, bits, "affine"),
        Some(scales) if mlxcel_core::array_dtype(scales) == dtype::UINT8 => (32, 4, "mxfp4"),
        Some(_) => {
            let has_biases = weights.contains_key(&format!("{prefix}.gate_proj.biases"));
            (
                gs,
                bits,
                mlxcel_core::layers::infer_quantization_mode(has_biases, gs, bits),
            )
        }
    }
}

/// Latent sparse MoE with sigmoid routing:
///
/// ```text
/// scores = sigmoid(gate(h).f32);  sel = scores + e_score_correction_bias
/// idx = top-k(sel);  w = take(scores, idx);  w /= sum(w) + 1e-20;  w *= routed_scaling_factor
/// z = routed_expert_down_proj(h)                       [N, latent]   (identity without the latent)
/// e = sum_k w_k * down_k(situ(up_k(z), gate_k(z)))
/// e = rms_norm(e; routed_expert_norm)  (latent_moe_use_norm)
/// out = routed_expert_up_proj(e) + shared_experts(h)
/// ```
pub(crate) struct KimiK3SparseMoE {
    gate: UnifiedLinear,
    e_score_correction_bias: Option<UniquePtr<MlxArray>>,
    routed_expert_down_proj: Option<UnifiedLinear>,
    routed_expert_norm: Option<RMSNorm>,
    routed_expert_up_proj: Option<UnifiedLinear>,
    switch_mlp: SwitchGLU,
    shared_experts: Option<KimiK3MLP>,
    num_experts_per_token: i32,
    routed_scaling_factor: f32,
    renormalize: bool,
}

impl KimiK3SparseMoE {
    pub(crate) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden = orig_shape[orig_shape.len() - 1];
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden])
        } else {
            mlxcel_core::copy(x)
        };
        let x_dtype = mlxcel_core::array_dtype(&x_flat);

        // Router: matmul in the activation dtype, sigmoid and selection in f32.
        let logits = self.gate.forward(&x_flat);
        let scores = mlxcel_core::sigmoid(&mlxcel_core::astype(&logits, dtype::FLOAT32));
        let selection = match &self.e_score_correction_bias {
            Some(bias) => mlxcel_core::add(&scores, bias),
            None => mlxcel_core::copy(&scores),
        };
        let k = self.num_experts_per_token;
        let n_tokens = mlxcel_core::array_shape(&selection)[0];
        let indices = mlxcel_core::argpartition(&mlxcel_core::negative(&selection), k - 1, -1);
        let topk_indices = mlxcel_core::slice(&indices, &[0, 0], &[n_tokens, k]);
        let mut topk_scores = mlxcel_core::take_along_axis(&scores, &topk_indices, -1);
        if k > 1 && self.renormalize {
            let eps = mlxcel_core::full_f32(&[1], 1e-20, dtype::FLOAT32);
            let sum = mlxcel_core::add(&mlxcel_core::sum_axis(&topk_scores, -1, true), &eps);
            topk_scores = mlxcel_core::divide(&topk_scores, &sum);
        }
        if self.routed_scaling_factor != 1.0 {
            topk_scores = mlxcel_core::multiply_scalar(&topk_scores, self.routed_scaling_factor);
        }

        // Routed experts on the latent (or the hidden state itself).
        let z = match &self.routed_expert_down_proj {
            Some(down) => down.forward(&x_flat),
            None => mlxcel_core::copy(&x_flat),
        };
        let expert_out = self.switch_mlp.forward(&z, &topk_indices);
        let mut y =
            crate::models::switch_layers::moe_weighted_sum(&expert_out, &topk_scores, x_dtype);
        if let Some(norm) = &self.routed_expert_norm {
            y = norm.forward(&y);
        }
        if let Some(up) = &self.routed_expert_up_proj {
            y = up.forward(&y);
        }
        if let Some(shared) = &self.shared_experts {
            y = mlxcel_core::add(&y, &shared.forward(&x_flat));
        }

        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&y, &orig_shape)
        } else {
            y
        }
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &KimiK3TextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let gate = UnifiedLinear::from_weights(weights, &format!("{prefix}.gate"), gs, bits)?;
        let e_score_correction_bias = weights
            .get(&format!("{prefix}.e_score_correction_bias"))
            .map(|w| mlxcel_core::astype(w, dtype::FLOAT32));

        let switch_prefix = format!("{prefix}.switch_mlp");
        // Sanitize counts the per-expert planes it stacks; a checkpoint that
        // already ships stacked planes never passes through that count.
        for leaf in ["gate_proj", "up_proj", "down_proj"] {
            check_axis(
                weights,
                &format!("{switch_prefix}.{leaf}.weight"),
                0,
                config.num_experts,
                "num_experts",
            )?;
        }
        check_axis(
            weights,
            &format!("{prefix}.gate.weight"),
            0,
            config.num_experts,
            "num_experts",
        )?;
        check_numel(
            weights,
            &format!("{prefix}.e_score_correction_bias"),
            config.num_experts,
            "num_experts",
        )?;
        let (expert_gs, expert_bits, expert_mode) =
            expert_quantization(weights, &switch_prefix, config);
        let switch_mlp = SwitchGLU::from_weights_with_mode(
            weights,
            &switch_prefix,
            expert_gs,
            expert_bits,
            expert_mode,
        )?
        .with_activation(config.situ_activation());

        let (routed_expert_down_proj, routed_expert_norm, routed_expert_up_proj) =
            if config.routed_expert_hidden_size.is_some() {
                let latent = config
                    .routed_expert_hidden_size
                    .unwrap_or(config.hidden_size);
                check_axis(
                    weights,
                    &format!("{prefix}.routed_expert_down_proj.weight"),
                    0,
                    latent,
                    "routed_expert_hidden_size",
                )?;
                let norm = if config.latent_moe_use_norm {
                    check_numel(
                        weights,
                        &format!("{prefix}.routed_expert_norm.weight"),
                        latent,
                        "routed_expert_hidden_size",
                    )?;
                    let w = take_weight(weights, &format!("{prefix}.routed_expert_norm.weight"))?;
                    Some(RMSNorm::new(w, config.rms_norm_eps))
                } else {
                    None
                };
                // The up-projection returns the routed branch to the residual
                // width; `reshape(&y, &orig_shape)` in `forward` throws inside
                // MLX on anything else.
                check_axis(
                    weights,
                    &format!("{prefix}.routed_expert_up_proj.weight"),
                    0,
                    config.hidden_size,
                    "hidden_size",
                )?;
                (
                    Some(UnifiedLinear::from_weights(
                        weights,
                        &format!("{prefix}.routed_expert_down_proj"),
                        gs,
                        bits,
                    )?),
                    norm,
                    Some(UnifiedLinear::from_weights(
                        weights,
                        &format!("{prefix}.routed_expert_up_proj"),
                        gs,
                        bits,
                    )?),
                )
            } else {
                (None, None, None)
            };

        let shared_experts = if config.num_shared_experts > 0 {
            Some(KimiK3MLP::from_weights(
                weights,
                config,
                &format!("{prefix}.shared_experts"),
            )?)
        } else {
            None
        };

        Ok(Self {
            gate,
            e_score_correction_bias,
            routed_expert_down_proj,
            routed_expert_norm,
            routed_expert_up_proj,
            switch_mlp,
            shared_experts,
            num_experts_per_token: config.num_experts_per_token as i32,
            routed_scaling_factor: config.routed_scaling_factor,
            renormalize: config.moe_renormalize,
        })
    }
}

enum MlpVariant {
    Dense(KimiK3MLP),
    MoE(KimiK3SparseMoE),
}

impl MlpVariant {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MlpVariant::Dense(mlp) => mlp.forward(x),
            MlpVariant::MoE(moe) => moe.forward(x),
        }
    }
}

enum AttentionVariant {
    Delta(KimiK3DeltaAttention),
    Mla(KimiK3MLAAttention),
}

/// The per-layer Attention Residuals weights.
struct LayerAttnRes {
    block_size: usize,
    /// `[D, 1]` float32 for the mix in front of the attention sublayer.
    w_attn: UniquePtr<MlxArray>,
    /// `[D, 1]` float32 for the mix in front of the MLP sublayer.
    w_mlp: UniquePtr<MlxArray>,
    eps: f32,
}

// Decoder layer.

pub(crate) struct KimiK3DecoderLayer {
    layer_idx: usize,
    is_linear: bool,
    self_attn: AttentionVariant,
    mlp: MlpVariant,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
    attn_res: Option<LayerAttnRes>,
}

impl KimiK3DecoderLayer {
    fn attention(
        &self,
        normed: &MlxArray,
        attn_mask: Option<&MlxArray>,
        cache: &mut KimiK3LayerCache,
    ) -> UniquePtr<MlxArray> {
        match (&self.self_attn, cache) {
            (AttentionVariant::Delta(attn), KimiK3LayerCache::Delta(c)) => attn.forward(normed, c),
            (AttentionVariant::Mla(attn), KimiK3LayerCache::Attn(c)) => {
                attn.forward(normed, attn_mask, c)
            }
            _ => panic!("kimi_k3: cache type mismatch at layer {}", self.layer_idx),
        }
    }

    /// One decoder layer. With Attention Residuals (`attn_res` set):
    ///
    /// ```text
    /// partial = x
    /// h = mix(blocks, partial, w_attn)
    /// if l % B == 0: blocks.push(partial); partial = None    (layer 0 stores the embeddings)
    /// y = attention(input_layernorm(h))
    /// partial = y if partial is None else partial + y
    /// h = mix(blocks, partial, w_mlp)
    /// return partial + mlp(post_attention_layernorm(h))
    /// ```
    ///
    /// Without them the layer is the ordinary `x + attn(norm(x))`, `+ mlp(norm(.))`.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        cache: &mut KimiK3LayerCache,
        blocks: &mut ResidualBlocks,
    ) -> UniquePtr<MlxArray> {
        let Some(res) = &self.attn_res else {
            let normed = self.input_layernorm.forward(x);
            let r = self.attention(&normed, attn_mask, cache);
            let h = mlxcel_core::add(x, &r);
            let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
            return mlxcel_core::add(&h, &mlp_out);
        };

        let h = attn_res_mix(blocks, x, &res.w_attn, res.eps);
        let starts_block = self.layer_idx.is_multiple_of(res.block_size);
        if starts_block {
            blocks.push(x, res.eps);
        }
        let y = self.attention(&self.input_layernorm.forward(&h), attn_mask, cache);
        let partial = if starts_block {
            y
        } else {
            mlxcel_core::add(x, &y)
        };
        let h = attn_res_mix(blocks, &partial, &res.w_mlp, res.eps);
        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&partial, &mlp_out)
    }

    fn attention_layer_state(
        &self,
        normed: &MlxArray,
        attn_mask: Option<&MlxArray>,
        state: &mut LayerState,
    ) -> UniquePtr<MlxArray> {
        match (&self.self_attn, state) {
            (AttentionVariant::Delta(attn), LayerState::Recurrent(rec)) => {
                let mut cache = KimiK3DeltaCache {
                    conv: rec.take(KIMI_K3_SLOTS[0]),
                    ssm: rec.take(KIMI_K3_SLOTS[1]),
                    offset: rec.offset,
                };
                let out = attn.forward(normed, &mut cache);
                rec.put(KIMI_K3_SLOTS[0], cache.conv);
                rec.put(KIMI_K3_SLOTS[1], cache.ssm);
                rec.offset = cache.offset;
                out
            }
            (AttentionVariant::Mla(attn), LayerState::Kv(c)) => attn.forward(normed, attn_mask, c),
            (_, other) => panic!(
                "kimi_k3: layer state mismatch at layer {} (got {})",
                self.layer_idx,
                other.storage_name()
            ),
        }
    }

    fn forward_layer_state(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        state: &mut LayerState,
        blocks: &mut ResidualBlocks,
    ) -> UniquePtr<MlxArray> {
        let Some(res) = &self.attn_res else {
            let normed = self.input_layernorm.forward(x);
            let r = self.attention_layer_state(&normed, attn_mask, state);
            let h = mlxcel_core::add(x, &r);
            let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
            return mlxcel_core::add(&h, &mlp_out);
        };

        let h = attn_res_mix(blocks, x, &res.w_attn, res.eps);
        let starts_block = self.layer_idx.is_multiple_of(res.block_size);
        if starts_block {
            blocks.push(x, res.eps);
        }
        let y = self.attention_layer_state(&self.input_layernorm.forward(&h), attn_mask, state);
        let partial = if starts_block {
            y
        } else {
            mlxcel_core::add(x, &y)
        };
        let h = attn_res_mix(blocks, &partial, &res.w_mlp, res.eps);
        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&partial, &mlp_out)
    }

    pub(crate) fn from_weights(
        weights: &WeightMap,
        config: &KimiK3TextConfig,
        layer_idx: usize,
        act_dtype: i32,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let is_linear = config.is_linear_layer(layer_idx);

        let self_attn = if is_linear {
            AttentionVariant::Delta(KimiK3DeltaAttention::from_weights(
                weights,
                config,
                &format!("{prefix}.self_attn"),
                act_dtype,
            )?)
        } else {
            AttentionVariant::Mla(KimiK3MLAAttention::from_weights(
                weights,
                config,
                &format!("{prefix}.self_attn"),
            )?)
        };

        let mlp = if config.is_moe_layer(layer_idx) {
            MlpVariant::MoE(KimiK3SparseMoE::from_weights(
                weights,
                config,
                &format!("{prefix}.mlp"),
            )?)
        } else {
            MlpVariant::Dense(KimiK3MLP::from_weights(
                weights,
                config,
                &format!("{prefix}.mlp"),
            )?)
        };

        let input_norm = take_weight(weights, &format!("{prefix}.input_layernorm.weight"))?;
        let post_norm = take_weight(
            weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
        )?;

        let attn_res = match config.attn_res_block_size {
            Some(block_size) => Some(LayerAttnRes {
                block_size,
                w_attn: load_attn_res_weight(
                    weights,
                    &format!("{prefix}.self_attention_res_proj.weight"),
                    &format!("{prefix}.self_attention_res_norm.weight"),
                    config.hidden_size,
                )?,
                w_mlp: load_attn_res_weight(
                    weights,
                    &format!("{prefix}.mlp_res_proj.weight"),
                    &format!("{prefix}.mlp_res_norm.weight"),
                    config.hidden_size,
                )?,
                eps: config.rms_norm_eps,
            }),
            None => None,
        };

        Ok(Self {
            layer_idx,
            is_linear,
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm, config.rms_norm_eps),
            attn_res,
        })
    }
}

// Model.

pub struct KimiK3Model {
    pub embed_tokens: UnifiedEmbedding,
    layers: Vec<KimiK3DecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
    /// Model-level `output_attn_res_{proj,norm}` mix applied after the last
    /// layer, `[D, 1]` float32 with its epsilon.
    output_attn_res: Option<(UniquePtr<MlxArray>, f32)>,
    /// Mixed layer state of the id-less single-sequence run. Scheduler
    /// sequences keep their layer state in the cache pool (issue #3327).
    fallback: RefCell<Vec<LayerState>>,
    /// Resolved per-layer KV cache modes, injected by the generator or the
    /// scheduler through [`LanguageModel::set_kv_cache_layer_modes`]. Only
    /// the MLA layers read it (#3162).
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
    /// The dtype of the embedding table, which is the dtype every layer
    /// runs its activations in (see `activation_dtype`).
    act_dtype: i32,
}

impl KimiK3Model {
    /// Run the decoder stack on `h` (`[B, T, D]`), returning the final hidden
    /// state before the output mix and the residual blocks of this call.
    pub(crate) fn run_layers(
        &self,
        h: UniquePtr<MlxArray>,
        attn_mask: Option<&MlxArray>,
        caches: &mut [KimiK3LayerCache],
    ) -> (UniquePtr<MlxArray>, ResidualBlocks) {
        let mut blocks = ResidualBlocks::new();
        let mut h = h;
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, attn_mask, cache, &mut blocks);
        }
        (h, blocks)
    }

    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KimiK3LayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.embed_tokens.forward(input_ids);
        self.forward_hidden(h, caches, None)
    }

    /// The dtype the decoder runs in: that of the embedding table.
    ///
    /// Used by: `vision::kimi_k3_vl` (casting pixel values before the tower).
    pub fn activation_dtype(&self) -> i32 {
        self.act_dtype
    }

    /// [`Self::forward`] from pre-computed input embeddings `[B, T, D]`
    /// instead of token ids: the Kimi K3 VLM scatters projected image
    /// features into the embedding stream before the first layer (#1342).
    /// Attention Residuals see the injected embeddings as their layer-0
    /// block, exactly as they see the looked-up ones.
    pub fn forward_with_input_embeddings(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [KimiK3LayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = if mlxcel_core::array_dtype(inputs_embeds) == self.act_dtype {
            mlxcel_core::copy(inputs_embeds)
        } else {
            mlxcel_core::astype(inputs_embeds, self.act_dtype)
        };
        self.forward_hidden(h, caches, None)
    }

    /// The layer stack, final norm and LM head over input embeddings `h`,
    /// projecting every position (`row == None`) or only position `row`
    /// (`[B, 1, vocab]`, the prefill's sampled row, #3070). The layers and
    /// the output Attention Residual mix run over the whole input either way.
    fn forward_hidden(
        &self,
        h: UniquePtr<MlxArray>,
        caches: &mut [KimiK3LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            self.layers.len(),
            "kimi_k3: cache cardinality must match layer count"
        );

        // No mask array: a multi-token MLA step runs MLX's causal mode inside
        // the rope-folded attention, over the live window its cache returns,
        // which masks the same keys as the additive `[L, L + offset]` mask (#3099).
        let (h, blocks) = self.run_layers(h, None, caches);
        let h = match &self.output_attn_res {
            Some((w, eps)) => attn_res_mix(&blocks, &h, w, *eps),
            None => h,
        };
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        if let Some(lm_head) = &self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn make_layer_caches(&self) -> Vec<KimiK3LayerCache> {
        make_layer_caches(&self.layers, &self.kv_cache_layer_modes)
    }

    fn layer_kind(is_linear: bool) -> LayerStateKind {
        if is_linear {
            LayerStateKind::Recurrent
        } else {
            LayerStateKind::Full
        }
    }

    fn make_layer_states(&self) -> Vec<LayerState> {
        self.layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                if layer.is_linear {
                    LayerState::Recurrent(RecurrentState::with_slots(&KIMI_K3_SLOTS))
                } else {
                    LayerState::Kv(KVCache::new_with_mode(
                        super::mla_batched::latent_pair_cache_mode(
                            self.kv_cache_layer_modes.mode_for_layer(idx),
                        ),
                    ))
                }
            })
            .collect()
    }

    fn check_state_row(&self, row_idx: usize, row: &[LayerState]) -> Result<(), String> {
        if row.len() != self.layers.len() {
            return Err(format!(
                "KimiK3 forward: row {row_idx} holds {} layers, model has {}",
                row.len(),
                self.layers.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(&self.layers).enumerate() {
            let expected = Self::layer_kind(layer.is_linear);
            if !state.matches_kind(&expected) {
                return Err(format!(
                    "KimiK3 forward: row {row_idx}, layer {layer_idx} holds {} storage, expected {expected:?}",
                    state.storage_name()
                ));
            }
        }
        Ok(())
    }

    fn forward_hidden_layer_state(
        &self,
        mut h: UniquePtr<MlxArray>,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            self.layers.len(),
            "kimi_k3: cache cardinality must match layer count"
        );
        let mut blocks = ResidualBlocks::new();
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward_layer_state(&h, None, cache, &mut blocks);
        }
        let h = match &self.output_attn_res {
            Some((w, eps)) => attn_res_mix(&blocks, &h, w, *eps),
            None => h,
        };
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);

        if let Some(lm_head) = &self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    fn embed_or_cast_inputs(
        &self,
        input_ids: &MlxArray,
        inputs_embeds: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match inputs_embeds {
            Some(embeds) if mlxcel_core::array_dtype(embeds) == self.act_dtype => {
                mlxcel_core::copy(embeds)
            }
            Some(embeds) => mlxcel_core::astype(embeds, self.act_dtype),
            None => self.embed_tokens.forward(input_ids),
        }
    }

    fn stack_delta_from_recurrent(rows: &[&RecurrentState]) -> Option<KimiK3DeltaCache> {
        if !super::recurrent_batch::recurrent_slots_uniform(rows, &KIMI_K3_SLOTS) {
            return None;
        }
        Some(KimiK3DeltaCache {
            conv: super::recurrent_batch::stack_optional_rows(
                &rows
                    .iter()
                    .map(|state| state.get(KIMI_K3_SLOTS[0]))
                    .collect::<Vec<_>>(),
            )
            .into_option(),
            ssm: super::recurrent_batch::stack_optional_rows(
                &rows
                    .iter()
                    .map(|state| state.get(KIMI_K3_SLOTS[1]))
                    .collect::<Vec<_>>(),
            )
            .into_option(),
            offset: 0,
        })
    }

    fn split_delta_into_recurrent(state: &KimiK3DeltaCache, rows: &mut [&mut RecurrentState]) {
        let batch = rows.len();
        let split = |field: &Option<UniquePtr<MlxArray>>| match field {
            Some(field) => super::recurrent_batch::split_rows(field, batch)
                .into_iter()
                .map(Some)
                .collect::<Vec<_>>(),
            None => (0..batch).map(|_| None).collect(),
        };
        let convs = split(&state.conv);
        let ssms = split(&state.ssm);
        for ((row, conv), ssm) in rows.iter_mut().zip(convs).zip(ssms) {
            row.put(KIMI_K3_SLOTS[0], conv);
            row.put(KIMI_K3_SLOTS[1], ssm);
            row.offset += 1;
        }
    }

    fn batch_states_uniform(&self, rows: &[&mut [LayerState]]) -> bool {
        self.layers.iter().enumerate().all(|(layer_idx, layer)| {
            if layer.is_linear {
                let states: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        row[layer_idx]
                            .as_recurrent()
                            .expect("preflighted recurrent layer state")
                    })
                    .collect();
                super::recurrent_batch::recurrent_slots_uniform(&states, &KIMI_K3_SLOTS)
            } else {
                true
            }
        })
    }

    fn forward_rows_with_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let outputs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .map(|(row, state)| {
                let input =
                    mlxcel_core::slice(input_ids, &[row as i32, 0], &[row as i32 + 1, shape[1]]);
                let h = self.embed_tokens.forward(&input);
                self.forward_hidden_layer_state(h, state, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
    }

    fn forward_batched_attention(
        &self,
        layer_idx: usize,
        x: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        match &self.layers[layer_idx].self_attn {
            AttentionVariant::Delta(attn) => {
                let states: Vec<_> = rows
                    .iter()
                    .map(|row| {
                        row[layer_idx]
                            .as_recurrent()
                            .expect("preflighted recurrent layer state")
                    })
                    .collect();
                let mut stacked = Self::stack_delta_from_recurrent(&states)
                    .expect("preflighted KimiK3 delta states");
                let output = attn.forward(x, &mut stacked);
                let mut rec_rows: Vec<_> = rows
                    .iter_mut()
                    .map(|row| {
                        row[layer_idx]
                            .as_recurrent_mut()
                            .expect("preflighted recurrent layer state")
                    })
                    .collect();
                Self::split_delta_into_recurrent(&stacked, &mut rec_rows);
                output
            }
            AttentionVariant::Mla(attn) => {
                let mut caches: Vec<_> = rows
                    .iter_mut()
                    .map(|row| {
                        row[layer_idx]
                            .as_kv_mut()
                            .expect("preflighted MLA layer state")
                    })
                    .collect();
                attn.forward_batched_decode(x, &mut caches)
            }
        }
    }

    fn forward_batched_decode_with_layer_states(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        if !self.batch_states_uniform(rows) {
            return self.forward_rows_with_states(input_ids, rows);
        }
        let mut h = self.embed_tokens.forward(input_ids);
        let mut blocks = ResidualBlocks::new();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let Some(res) = &layer.attn_res {
                let mixed = attn_res_mix(&blocks, &h, &res.w_attn, res.eps);
                let starts_block = layer.layer_idx.is_multiple_of(res.block_size);
                if starts_block {
                    blocks.push(&h, res.eps);
                }
                let attention = self.forward_batched_attention(
                    layer_idx,
                    &layer.input_layernorm.forward(&mixed),
                    rows,
                );
                let partial = if starts_block {
                    attention
                } else {
                    mlxcel_core::add(&h, &attention)
                };
                let mixed = attn_res_mix(&blocks, &partial, &res.w_mlp, res.eps);
                let mlp = layer
                    .mlp
                    .forward(&layer.post_attention_layernorm.forward(&mixed));
                h = mlxcel_core::add(&partial, &mlp);
            } else {
                let attention = self.forward_batched_attention(
                    layer_idx,
                    &layer.input_layernorm.forward(&h),
                    rows,
                );
                h = mlxcel_core::add(&h, &attention);
                let mlp = layer
                    .mlp
                    .forward(&layer.post_attention_layernorm.forward(&h));
                h = mlxcel_core::add(&h, &mlp);
            }
        }
        let h = match &self.output_attn_res {
            Some((weight, eps)) => attn_res_mix(&blocks, &h, weight, *eps),
            None => h,
        };
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, KimiK3Config), String> {
        let model_dir = model_dir.as_ref();

        tracing::info!("[KimiK3] Loading config...");
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config = KimiK3Config::from_json_str(&config_str)?;
        let text = &config.text_config;

        let n_linear = (0..text.num_hidden_layers)
            .filter(|&i| text.is_linear_layer(i))
            .count();
        let n_moe = (0..text.num_hidden_layers)
            .filter(|&i| text.is_moe_layer(i))
            .count();
        tracing::info!(
            "[KimiK3] Config loaded: {} layers ({} MLA, {} KDA, {} MoE), attn_res_block_size {:?}",
            text.num_hidden_layers,
            text.num_hidden_layers - n_linear,
            n_linear,
            n_moe,
            text.attn_res_block_size
        );

        tracing::info!("[KimiK3] Loading weights...");
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = Self::sanitize_weights(weights, text)?;

        tracing::info!("[KimiK3] Building model...");
        let mut model = Self::from_weights(&weights, text)?;
        model.set_eos_token_ids(config.eos_token_ids());
        model.set_eos_token_ids(crate::loading::read_eos_token_ids(model_dir));

        tracing::info!("[KimiK3] Model loaded successfully");
        Ok((model, config))
    }

    /// Rewrite the checkpoint's keys into the layout [`Self::from_weights`]
    /// reads. Idempotent. See `kimi_k3_sanitize.rs`.
    pub fn sanitize_weights(
        weights: WeightMap,
        config: &KimiK3TextConfig,
    ) -> Result<WeightMap, String> {
        sanitize::sanitize_weights(weights, config)
    }

    pub fn from_weights(weights: &WeightMap, config: &KimiK3TextConfig) -> Result<Self, String> {
        config.validate()?;
        let gs = config.group_size();
        let bits = config.bits();

        check_axis(
            weights,
            "model.embed_tokens.weight",
            0,
            config.vocab_size,
            "vocab_size",
        )?;
        check_numel(
            weights,
            "model.norm.weight",
            config.hidden_size,
            "hidden_size",
        )?;
        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;
        let act_dtype = activation_dtype(weights);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(KimiK3DecoderLayer::from_weights(
                weights, config, i, act_dtype,
            )?);
        }

        let norm_weight = take_weight(weights, "model.norm.weight")?;
        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(weights, "lm_head", gs, bits)?)
        };

        let output_attn_res = if config.use_attn_residuals() {
            Some((
                load_attn_res_weight(
                    weights,
                    "model.output_attn_res_proj.weight",
                    "model.output_attn_res_norm.weight",
                    config.hidden_size,
                )?,
                config.rms_norm_eps,
            ))
        } else {
            None
        };

        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let fallback: Vec<LayerState> = layers
            .iter()
            .map(|layer| {
                if layer.is_linear {
                    LayerState::Recurrent(RecurrentState::with_slots(&KIMI_K3_SLOTS))
                } else {
                    LayerState::Kv(KVCache::new())
                }
            })
            .collect();
        let eos_token_ids = super::parse_optional_eos_token_ids(&config.eos_token_id);

        Ok(Self {
            embed_tokens,
            layers,
            norm: RMSNorm::new(norm_weight, config.rms_norm_eps),
            lm_head,
            tie_word_embeddings: config.tie_word_embeddings,
            output_attn_res,
            fallback: RefCell::new(fallback),
            kv_cache_layer_modes,
            eos_token_ids,
            act_dtype,
        })
    }

    pub(crate) fn set_eos_token_ids(&mut self, eos_token_ids: Vec<i32>) {
        if !eos_token_ids.is_empty() {
            self.eos_token_ids = eos_token_ids;
        }
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Kimi K3 state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence_with_embeddings(input_ids, None, seq_id)
    }

    /// [`Self::forward_for_sequence`] with optional pre-computed embeddings.
    ///
    /// Used by: `vision::kimi_k3_vl::KimiK3VLModel` (VLM prefill).
    pub(crate) fn forward_for_sequence_with_embeddings(
        &self,
        input_ids: &MlxArray,
        inputs_embeds: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_for_sequence(input_ids, inputs_embeds, seq_id, None)
    }

    /// [`Self::forward_for_sequence_with_embeddings`] projecting every
    /// position (`row == None`) or only position `row` (`[B, 1, vocab]`, the
    /// prefill's sampled row, #3070), against the fallback slot.
    ///
    /// Used by: [`Self::forward_for_sequence_with_embeddings`], this model's
    /// `LanguageModel::last_row_logits` and `vision::kimi_k3_vl`'s.
    pub(crate) fn forward_rows_for_sequence(
        &self,
        input_ids: &MlxArray,
        inputs_embeds: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            Self::refuse_sequence_id(seq_id);
        }
        let seq_len = mlxcel_core::array_shape(input_ids)[1];
        let mut caches = self.fallback.borrow_mut();
        if seq_len > 1 {
            *caches = self.make_layer_states();
        }
        let h = self.embed_or_cast_inputs(input_ids, inputs_embeds);
        self.forward_hidden_layer_state(h, &mut caches, row)
    }

    fn forward_batched_rows_sequential(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let input_0 = mlxcel_core::slice(input_ids, &[0, 0], &[1, shape[1]]);
        let mut result = self.forward_with_sequence_id(&input_0, None, batch_caches[0], None);
        for (i, caches) in batch_caches.iter_mut().enumerate().skip(1) {
            let input_i = mlxcel_core::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, shape[1]]);
            let logits_i = self.forward_with_sequence_id(&input_i, None, caches, None);
            result = mlxcel_core::concatenate(&result, &logits_i, 0);
        }
        result
    }
}

/// The `kimi_k3` family tag and hybrid snapshot encoding (issue #3327).
pub(crate) const KIMI_K3_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "kimi_k3",
    label: "Kimi K3",
    encoding: LayerStateEncoding::Hybrid,
};

impl LanguageModel for KimiK3Model {
    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.layers
                .iter()
                .map(|layer| Self::layer_kind(layer.is_linear))
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.make_layer_states())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(KIMI_K3_LAYER_STATE_SNAPSHOT)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    /// What each layer stores, by the builder's own rule: an MLA layer holds
    /// its table mode (fp16 or the affine int8 latent, #3162), a KDA layer no
    /// KV (issue #2790). Before a table is injected every MLA layer is fp16.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        Some(
            (0..self.layers.len())
                .map(|idx| {
                    let kind = Self::layer_kind(self.layers[idx].is_linear);
                    kind.stored_mode(super::mla_batched::latent_pair_cache_mode(
                        self.kv_cache_layer_modes.mode_for_layer(idx),
                    ))
                })
                .collect(),
        )
    }

    /// Record the resolved per-layer table and rebuild the fallback slot so
    /// it is not left holding caches in the previous mode. Both injection
    /// sites run before any sequence exists.
    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Padding tokens corrupt the KDA recurrent state.
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    /// Prefill through the cache-less [`LanguageModel::forward`] entry point
    /// runs in one pass for this family.
    fn supports_chunked_prefill(&self) -> bool {
        false
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = self.make_layer_states();
        Vec::new()
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None)
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = self.make_layer_states();
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        if shape.len() != 2 || shape[0] as usize != rows.len() {
            return Err(format!(
                "KimiK3 forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_state_row(row_idx, row)?;
        }
        if let [state] = rows {
            let h = self.embed_or_cast_inputs(request.input_ids, request.input_embeddings);
            return Ok(self.forward_hidden_layer_state(h, state, request.last_pos));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "KimiK3 forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        if shape[1] != 1 || request.mask.is_some() {
            return Ok(self.forward_rows_with_states(request.input_ids, rows));
        }
        Ok(self.forward_batched_decode_with_layer_states(request.input_ids, rows))
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, seq_id)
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
        // The trait's embeddings forward is the default, which ignores them:
        // decline so that path keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_rows_for_sequence(input_ids, None, seq_id, Some(last_pos)))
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
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape.len(), 2, "KimiK3 batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "KimiK3 input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "KimiK3 requires one sequence id per batch row"
            );
            let mut unique = std::collections::HashSet::with_capacity(ids.len());
            for &id in ids {
                assert!(
                    unique.insert(id),
                    "KimiK3 batched decode: duplicate sequence {id}"
                );
            }
        }
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            Self::refuse_sequence_id(seq_id);
        }
        match batch_caches.len() {
            0 => mlxcel_core::zeros(&[0, 1, 1], dtype::FLOAT32),
            1 => self.forward_with_sequence_id(input_ids, None, batch_caches[0], None),
            _ => self.forward_batched_rows_sequential(input_ids, batch_caches),
        }
    }
}

#[cfg(test)]
#[path = "kimi_k3_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "kimi_k3_latent_tests.rs"]
mod latent_tests;
