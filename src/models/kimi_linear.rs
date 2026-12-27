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

//! KimiLinear: Hybrid MLA (Multi-head Latent Attention) + GatedDeltaNet model
//!
//! Key Features:
//! - KimiMLAAttention: Multi-head Latent Attention with KV compression
//! - KimiDeltaAttention: Linear attention via GatedDeltaNet with ShortConv1d
//! - Sparse MoE with grouped top-k routing (sigmoid/softmax)
//! - Per-head MultiLinear projections for MLA
//!
//! Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/kimi_linear.py

use crate::models::gated_delta::{QK_L2NORM_EPS, gated_delta_update, normalize_qk};
use crate::models::switch_layers::SwitchGLU;
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::dtype;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, MlaPlaneDims, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{silu, stack_arrays};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use super::model_owned::KvCacheLayerModes;

/// The KDA linear-attention tensor slots of a recurrent layer, in snapshot order.
const KIMI_LINEAR_SLOTS: [&str; 4] = ["q_conv_state", "k_conv_state", "v_conv_state", "ssm_state"];

// Configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LinearAttnConfig {
    pub kda_layers: Vec<usize>,
    pub num_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_conv_kernel")]
    pub short_conv_kernel_size: usize,
}

fn default_conv_kernel() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct KimiLinearConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub linear_attn_config: LinearAttnConfig,
    pub num_experts: usize,
    pub moe_intermediate_size: usize,
    pub kv_lora_rank: usize,

    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub qk_nope_head_dim: Option<usize>,
    pub qk_rope_head_dim: Option<usize>,
    pub v_head_dim: Option<usize>,
    #[serde(default)]
    pub mla_use_nope: bool,
    #[serde(default = "default_one_usize")]
    pub num_experts_per_token: usize,
    #[serde(default)]
    pub num_shared_experts: usize,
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
    #[serde(default = "default_one_usize")]
    pub num_expert_group: usize,
    #[serde(default = "default_one_usize")]
    pub topk_group: usize,
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
}

mlxcel_core::impl_rope_lifting_deserialize!(KimiLinearConfig);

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

impl KimiLinearConfig {
    pub fn group_size(&self) -> i32 {
        self.quantization.as_ref().map_or(64, |q| q.group_size)
    }
    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map_or(4, |q| q.bits)
    }
    pub fn qk_nope(&self) -> usize {
        self.qk_nope_head_dim.unwrap_or(self.head_dim)
    }
    pub fn qk_rope(&self) -> usize {
        self.qk_rope_head_dim.unwrap_or(0)
    }
    pub fn q_head_dim(&self) -> usize {
        self.qk_nope() + self.qk_rope()
    }
    pub fn v_head(&self) -> usize {
        self.v_head_dim.unwrap_or(self.head_dim)
    }
    pub fn is_linear_layer(&self, idx: usize) -> bool {
        self.linear_attn_config.kda_layers.contains(&(idx + 1))
    }
    pub fn is_moe_layer(&self, idx: usize) -> bool {
        self.num_experts > 0
            && idx >= self.first_k_dense_replace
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
}

// MultiLinear - Per-head matrix multiply (dense or quantized).
/// Per-head linear projection used in MLA.
/// Weight shape: [num_heads, output_dims, input_dims]
///
/// Used by: KimiLinear (MLA attention), KimiK3 (MLA attention), Glm5Next
/// (sparse MLA `embed_q` / `unembed_out`, `glm5_next_attention.rs`)
pub(crate) struct MultiLinear {
    weight: UniquePtr<MlxArray>,
    scales: Option<UniquePtr<MlxArray>>,
    biases: Option<UniquePtr<MlxArray>>,
    group_size: i32,
    bits: i32,
    is_quantized: bool,
    /// Quantization mode resolved at load from the planes the checkpoint
    /// actually ships, never hardcoded. `"affine"` for a `.biases`-carrying
    /// plane, one of the block-float modes otherwise. See
    /// [`Self::from_weights`] for why this is not read from `config.json`.
    mode: &'static str,
}

impl MultiLinear {
    pub(crate) fn forward(&self, x: &MlxArray, transpose: bool) -> UniquePtr<MlxArray> {
        if self.is_quantized {
            let biases_ptr = self
                .biases
                .as_ref()
                .map(|b| b.as_ref().unwrap() as *const _)
                .unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::quantized_matmul(
                    x,
                    &self.weight,
                    self.scales.as_ref().unwrap(),
                    biases_ptr,
                    transpose,
                    self.group_size,
                    self.bits,
                    self.mode,
                )
            }
        } else if transpose {
            let w = mlxcel_core::swap_axes(&self.weight, -1, -2);
            mlxcel_core::matmul(x, &w)
        } else {
            mlxcel_core::matmul(x, &self.weight)
        }
    }

    /// Load a per-head MLA projection.
    ///
    /// A plane that carries `.scales` is loaded through
    /// [`mlxcel_core::layers::QuantizedMultiLinear::from_weights`], the loader
    /// DeepSeek V3 and its siblings use, and its resolved weight, scales,
    /// biases, `group_size`, `bits` and mode are moved into this struct. That
    /// loader owns every check on the pair `forward` hands `quantized_matmul`:
    /// the `group_size` / `bits` bound (issue #958) and its refusal of 1-bit
    /// planes, the scales and biases leading axes against the weight's (issue
    /// #4107, an out-of-bounds GPU read otherwise), a `uint32` packed weight,
    /// the packed width against
    /// the scales width with the affine width solved from the shapes (issue
    /// #2356), a bias-free plane's `uint8` scales and block-float layout read
    /// from its shapes (issues #4061, #4110), the mode/biases pairing (issue
    /// #1026) and the running backend's kernel support (issue #1806). Every
    /// one of those, missed, is a C++ throw inside `quantized_matmul`, which
    /// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`,
    /// so it is an uncatchable abort at the first MLA forward rather than a
    /// load error. Delegating rather than copying the checks keeps this
    /// loader from drifting behind the core one again (issue #4113).
    ///
    /// The mode is inferred from `.biases` presence rather than read from
    /// `config.json`: KimiLinear's local `Quantization` carries only
    /// `group_size` and `bits`, and every other layer in this family already
    /// infers, so a declared mode here alone would make one projection
    /// disagree with the rest of the model.
    ///
    /// This path is reachable today, not merely defended against a future
    /// sanitizer change. `sanitize_weights` only inserts a dense
    /// `embed_q.weight` / `unembed_out.weight` pair inside the
    /// `if weights.contains_key(&kv_b_key)` guard, where `kv_b_key` is
    /// `{attn_prefix}.kv_b_proj.weight`; when a checkpoint carries no
    /// `kv_b_proj.weight` at all, that whole decomposition block is skipped,
    /// so any `embed_q` / `unembed_out` planes the checkpoint shipped itself
    /// pass through sanitization untouched. `MlaAttention::from_weights`
    /// then calls this loader unconditionally for every non-linear-attention
    /// layer, so a checkpoint that ships pre-decomposed, quantized
    /// `embed_q.weight` plus `embed_q.scales` (and the matching pair for
    /// `unembed_out`) with no `kv_b_proj.weight` to decompose from lands
    /// here with `is_quantized == true`. Do not delete this branch as dead
    /// code: it is live for that checkpoint shape.
    pub(crate) fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        if weights.contains_key(&format!("{prefix}.scales")) {
            let q = mlxcel_core::layers::QuantizedMultiLinear::from_weights(
                weights, prefix, group_size, bits,
            )?;
            return Ok(Self {
                weight: q.weight,
                scales: Some(q.scales),
                biases: q.biases,
                group_size: q.group_size,
                bits: q.bits,
                is_quantized: true,
                mode: q.mode,
            });
        }

        let weight = weights
            .get(&format!("{}.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing MultiLinear weight: {}", prefix))?;
        // A 1-D, 2-D or integer plane throws inside `swap_axes` / `matmul` at
        // the first forward, uncatchably (issue #4115).
        mlxcel_core::layers::check_dense_mla_plane(prefix, &weight)?;

        // The pair and the mode are inert on the dense `matmul` path, so they
        // are neither resolved nor enforced for a projection with no packing.
        Ok(Self {
            weight,
            scales: None,
            biases: None,
            group_size,
            bits,
            is_quantized: false,
            mode: "affine",
        })
    }
}

impl MultiLinear {
    /// Check the loaded plane against the `[heads, out, in]` the config
    /// implies, `in` unpacked at the resolved bits for a quantized plane
    /// (issue #4115). The same check the core `MultiLinear::check_dims` runs.
    pub(crate) fn check_dims(
        &self,
        prefix: &str,
        heads: usize,
        out: usize,
        input: usize,
    ) -> Result<(), String> {
        let shape = mlxcel_core::array_shape(&self.weight);
        let packed_bits = self.is_quantized.then_some(self.bits);
        mlxcel_core::layers::check_mla_plane_dims(prefix, &shape, packed_bits, heads, out, input)
    }

    /// Load `{prefix}.embed_q` and `{prefix}.unembed_out` and check each
    /// against `dims`, as the core `MultiLinear::load_mla_pair` does.
    ///
    /// Used by: KimiLinear, Kimi K3 and Raon1Mini / Raon1Nano (through
    /// `KimiK3MLAAttention::from_spec`), GLM-5 Next
    pub(crate) fn load_mla_pair(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        dims: MlaPlaneDims,
    ) -> Result<(Self, Self), String> {
        let embed_prefix = format!("{prefix}.embed_q");
        let unembed_prefix = format!("{prefix}.unembed_out");
        let embed_q = Self::from_weights(weights, &embed_prefix, group_size, bits)?;
        let (h, o, i) = dims.embed_q();
        embed_q.check_dims(&embed_prefix, h, o, i)?;
        let unembed_out = Self::from_weights(weights, &unembed_prefix, group_size, bits)?;
        let (h, o, i) = dims.unembed_out();
        unembed_out.check_dims(&unembed_prefix, h, o, i)?;
        Ok((embed_q, unembed_out))
    }
}

// ShortConv1d - Depthwise convolution with state.
/// Short depthwise convolution with manual state management.
/// Used for preprocessing Q, K, V in delta attention layers.
///
/// Used by: KimiLinear (Delta attention, one per projection), KimiK3 (Delta
/// attention, one fused instance over the concatenated q/k/v channels),
/// BailingMoeV3 (KDA, one per projection)
pub(crate) struct ShortConv1d {
    /// `[channels, kernel, 1]`, the MLX depthwise layout.
    pub(crate) conv_weight: UniquePtr<MlxArray>,
    pub(crate) kernel_size: usize,
    pub(crate) channels: usize,
}

impl ShortConv1d {
    /// Wrap an already-sanitized `[channels, kernel, 1]` weight.
    ///
    /// Used by: KimiK3, BailingMoeV3
    pub(crate) fn new(
        conv_weight: UniquePtr<MlxArray>,
        kernel_size: usize,
        channels: usize,
    ) -> Self {
        Self {
            conv_weight,
            kernel_size,
            channels,
        }
    }

    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        state: Option<&MlxArray>,
        mask: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];

        // Apply mask: zero out masked positions
        let x = if let Some(m) = mask {
            let m_exp = mlxcel_core::expand_dims(m, -1);
            let zero = mlxcel_core::full_f32(&[1], 0.0, mlxcel_core::array_dtype(x));
            mlxcel_core::where_cond(&m_exp, x, &zero)
        } else {
            mlxcel_core::copy(x)
        };

        // Get or create state
        let state = if let Some(s) = state {
            mlxcel_core::copy(s)
        } else {
            mlxcel_core::zeros(
                &[b, (self.kernel_size - 1) as i32, self.channels as i32],
                mlxcel_core::array_dtype(&x),
            )
        };

        // Concatenate [state, x] along time axis
        let conv_input = concatenate(&state, &x, 1);

        // Apply depthwise conv1d + SiLU
        let conv_out = mlxcel_core::conv1d(
            &conv_input,
            &self.conv_weight,
            1, // stride
            0, // padding
            1, // dilation
            self.channels as i32,
        );
        let conv_out = silu(&conv_out);

        // Extract new state: last kernel_size-1 positions from conv_input.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // conv_input is not held until the caches are evaluated.
        let n_keep = (self.kernel_size - 1) as i32;
        let new_state = mlxcel_core::utils::materialized_state_tail(&conv_input, n_keep);

        (conv_out, new_state)
    }

    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        config: &KimiLinearConfig,
    ) -> Result<Self, String> {
        let channels = config.delta_projection_dim();
        let kernel_size = config.linear_attn_config.short_conv_kernel_size;

        let conv_weight = weights
            .get(&format!("{}.conv.weight", prefix))
            .map(|w| {
                let shape = mlxcel_core::array_shape(w);
                if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                    mlxcel_core::swap_axes(w, -1, -2)
                } else {
                    mlxcel_core::copy(w)
                }
            })
            .ok_or_else(|| format!("Missing conv weight: {}", prefix))?;

        Ok(Self {
            conv_weight,
            kernel_size,
            channels,
        })
    }
}

// Cache Types.
/// Cache for KimiDeltaAttention layers (4 elements).
///
/// Used by: KimiLinear, BailingMoeV3 (KDA layers)
pub struct KimiDeltaCache {
    pub q_conv_state: Option<UniquePtr<MlxArray>>,
    pub k_conv_state: Option<UniquePtr<MlxArray>>,
    pub v_conv_state: Option<UniquePtr<MlxArray>>,
    pub ssm_state: Option<UniquePtr<MlxArray>>,
    pub offset: i32,
}

impl KimiDeltaCache {
    pub fn new() -> Self {
        Self {
            q_conv_state: None,
            k_conv_state: None,
            v_conv_state: None,
            ssm_state: None,
            offset: 0,
        }
    }

    pub fn advance(&mut self, step: i32) {
        self.offset += step;
    }
}

impl Default for KimiDeltaCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Mixed cache type for KimiLinear layers
pub enum KimiLinearCache {
    MLA(KVCache),
    Delta(KimiDeltaCache),
}

impl KimiLinearCache {
    pub fn offset(&self) -> i32 {
        match self {
            KimiLinearCache::MLA(kv) => kv.offset,
            KimiLinearCache::Delta(d) => d.offset,
        }
    }
}

/// One cache per layer: KDA state for a linear layer, and for an MLA layer a
/// latent-pair `KVCache` in the table's mode for that layer index (fp16 when
/// no table was injected). The table is indexed by layer, so a KDA layer's
/// entry is simply unused (#3162).
fn make_kimi_caches_from_layers(
    layers: &[KimiDecoderLayer],
    modes: &KvCacheLayerModes,
) -> Vec<KimiLinearCache> {
    layers
        .iter()
        .enumerate()
        .map(|(idx, layer)| {
            if layer.is_linear {
                KimiLinearCache::Delta(KimiDeltaCache::new())
            } else {
                KimiLinearCache::MLA(KVCache::new_with_mode(
                    super::mla_batched::latent_pair_cache_mode(modes.mode_for_layer(idx)),
                ))
            }
        })
        .collect()
}

// KimiMLAAttention - Multi-head Latent Attention.
struct KimiMLAAttention {
    q_proj: UnifiedLinear,
    kv_a_proj_with_mqa: UnifiedLinear,
    kv_a_layernorm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    o_proj: UnifiedLinear,

    num_heads: i32,
    qk_nope_head_dim: i32,
    qk_rope_head_dim: i32,
    q_head_dim: i32,
    _v_head_dim: i32,
    kv_lora_rank: i32,
    scale: f32,
}

/// Apply the repository's additive attention mask to MLA positional scores.
///
/// [`create_causal_mask`] produces zero for visible keys and negative infinity
/// for blocked keys. Keep that representation additive here instead of using
/// it as a boolean condition: zero would become `false`, reversing the mask
/// and leaving the final prefill row entirely blocked.
fn apply_mla_causal_mask(scores: &MlxArray, mask: &MlxArray) -> UniquePtr<MlxArray> {
    let mask = mla_mask_in_dtype(mask, mlxcel_core::array_dtype(scores));
    mlxcel_core::add(scores, &mask)
}

/// `mask` in the positional scores' dtype, the form [`apply_mla_causal_mask`]
/// adds. The quantized decode adds the same array to its rope-score term.
fn mla_mask_in_dtype(mask: &MlxArray, dtype: i32) -> UniquePtr<MlxArray> {
    if mlxcel_core::array_dtype(mask) == dtype {
        mlxcel_core::copy(mask)
    } else {
        mlxcel_core::astype(mask, dtype)
    }
}

impl KimiMLAAttention {
    /// The layer's MLA shape, for the latent cache view.
    fn geometry(&self) -> mlxcel_core::mla::MlaGeometry {
        super::mla_batched::mla_geometry(
            self.num_heads,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self._v_head_dim,
        )
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let q = self.q_proj.forward(x);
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
            "kimi_linear",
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
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, 1, -1]);
        self.o_proj.forward(&output)
    }

    /// MLA self-attention over `x` `[B, L, hidden]`.
    ///
    /// `mask == None` is causal for a multi-token step (MLX's causal mode over
    /// the live window) and unmasked for a single query; `Some` is an additive
    /// mask broadcastable to `[B, H, L, S]`, applied as given.
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KVCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Q projection: [B, L, hidden] -> [B, L, num_heads, q_head_dim]
        let q = self.q_proj.forward(x);
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.q_head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]); // [B, H, L, q_head_dim]

        // Split q into nope and pe components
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

        // KV compression: [B, L, hidden] -> [B, L, kv_lora_rank + qk_rope_head_dim]
        let compressed_kv = self.kv_a_proj_with_mqa.forward(x);
        let compressed = mlxcel_core::slice(&compressed_kv, &[0, 0, 0], &[b, l, self.kv_lora_rank]);
        let k_pe = mlxcel_core::slice(
            &compressed_kv,
            &[0, 0, self.kv_lora_rank],
            &[b, l, self.kv_lora_rank + self.qk_rope_head_dim],
        );

        // k_pe: [B, L, qk_rope] -> [B, 1, L, qk_rope]
        let k_pe = mlxcel_core::reshape(&k_pe, &[b, l, 1, self.qk_rope_head_dim]);
        let k_pe = mlxcel_core::transpose_axes(&k_pe, &[0, 2, 1, 3]);

        // kv_latent: layernorm then expand to [B, 1, L, kv_lora_rank]
        let kv_latent = self.kv_a_layernorm.forward(&compressed);
        let kv_latent = mlxcel_core::expand_dims(&kv_latent, 1);

        // Update KV cache (stores kv_latent as "keys" and k_pe as "values").
        // An `int8` cache stores the latent as the affine group-64 triple and
        // hands back a quantized window; the fresh chunk is quantized before
        // this step reads it, so a prefill reads what later decode steps read
        // (#3162). An fp16 cache is updated exactly as before.
        let window = super::mla_batched::store_latent_step(
            cache,
            self.geometry(),
            kv_latent,
            k_pe,
            "kimi_linear",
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
            self._v_head_dim as usize,
        );

        // A quantized window's one absorbed query goes to
        // `quantized_absorbed_attention`, which runs the fused kernel's
        // quantized variant where it applies (Metal, unmasked, up to
        // `FUSED_DECODE_QUANTIZED_MAX_KEYS` keys, #3156; records
        // `AbsorbedFused`) and the #3155 composed decode on the packed rows
        // otherwise (records `AbsorbedComposed`). The caller's additive mask
        // is cast to the score dtype, as `apply_mla_causal_mask` does, and
        // added to the rope-score term where the dense code adds it. Every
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
                let q_latent = self.embed_q.forward(&q_nope, true);
                let mask = mask.map(|m| mla_mask_in_dtype(m, mlxcel_core::array_dtype(&q_pe)));
                let output = mlxcel_core::mla::quantized_absorbed_attention(
                    &q_latent,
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
                let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
                let output = mlxcel_core::reshape(&output, &[b, l, -1]);
                return self.o_proj.forward(&output);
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
            // Multi-token step (issue #3099): fold the positional half into the
            // SDPA head dim, `[q_nope | q_pe] . [k | k_pe]`, through
            // `rope_folded_attention` instead of materializing the
            // `[B, H, L, S]` nope, positional, summed and softmax score
            // tensors by hand. A maskless step is causal over the live window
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
                let q_latent = self.embed_q.forward(&q_nope, true); // [B, H, L, kv_lora_rank]
                let attn_out = mlxcel_core::mla::rope_folded_attention(
                    &q_latent,
                    &q_pe,
                    &cached_latent,
                    &cached_k_pe,
                    &cached_latent,
                    self.scale,
                    folded_mask,
                );
                self.unembed_out.forward(&attn_out, true) // [B, H, L, v_head_dim]
            } else {
                // Materialize: expand KV from latent to full dimension.
                let k = self.embed_q.forward(&cached_latent, false); // [B, H, S, qk_nope_head_dim]
                let v = self.unembed_out.forward(&cached_latent, true); // [B, H, S, v_head_dim]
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
            let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
            let output = mlxcel_core::reshape(&output, &[b, l, -1]);
            return self.o_proj.forward(&output);
        }

        // Single-token decode keeps the manual form: its score row is one
        // `[B, H, 1, S]` slice.
        // PE scoring: (q_pe * scale) @ k_pe^T -> [B, H, 1, S]
        let scale_arr = mlxcel_core::full_f32(&[1], self.scale, mlxcel_core::array_dtype(&q_pe));
        let q_pe_scaled = mlxcel_core::multiply(&q_pe, &scale_arr);
        let k_pe_t = mlxcel_core::swap_axes(&cached_k_pe, -1, -2);
        let mut pe_scores = mlxcel_core::matmul(&q_pe_scaled, &k_pe_t);

        // Apply the additive causal mask to positional scores.
        if let Some(m) = mask {
            pe_scores = apply_mla_causal_mask(&pe_scores, m);
        }

        // MLA attention: absorbed or materializing, chosen by the cost model
        // above rather than by the query count alone.
        let output = if absorbed {
            // Absorbed: work in latent space
            let q_nope = self.embed_q.forward(&q_nope, true); // [B, H, L, kv_lora_rank]
            // k = v = cached_latent: [B, 1, S, kv_lora_rank]

            // Manual attention: scores = (q_nope * scale) @ k^T + pe_scores
            let q_nope_scaled = mlxcel_core::multiply(&q_nope, &scale_arr);
            let k_t = mlxcel_core::swap_axes(&cached_latent, -1, -2);
            let nope_scores = mlxcel_core::matmul(&q_nope_scaled, &k_t);
            let scores = mlxcel_core::add(&nope_scores, &pe_scores);
            let weights = mlxcel_core::softmax(&scores, -1);
            let attn_out = mlxcel_core::matmul(&weights, &cached_latent);

            // Project from latent to output space
            self.unembed_out.forward(&attn_out, true) // [B, H, L, v_head_dim]
        } else {
            // Materialize: expand KV from latent to full dimension
            let k = self.embed_q.forward(&cached_latent, false); // [B, H, L, qk_nope_head_dim]
            let v = self.unembed_out.forward(&cached_latent, true); // [B, H, L, v_head_dim]

            // Manual attention: scores = (q_nope * scale) @ k^T + pe_scores
            let q_nope_scaled = mlxcel_core::multiply(&q_nope, &scale_arr);
            let k_t = mlxcel_core::swap_axes(&k, -1, -2);
            let nope_scores = mlxcel_core::matmul(&q_nope_scaled, &k_t);
            let scores = mlxcel_core::add(&nope_scores, &pe_scores);
            let weights = mlxcel_core::softmax(&scores, -1);
            mlxcel_core::matmul(&weights, &v) // [B, H, L, v_head_dim]
        };

        // Transpose and reshape: [B, H, L, v_head_dim] -> [B, L, H*v_head_dim]
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);

        self.o_proj.forward(&output)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &KimiLinearConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let q_proj = UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), gs, bits)?;
        let kv_a_proj_with_mqa = UnifiedLinear::from_weights(
            weights,
            &format!("{}.kv_a_proj_with_mqa", prefix),
            gs,
            bits,
        )?;

        let kv_norm_weight = weights
            .get(&format!("{}.kv_a_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing kv_a_layernorm weight: {}", prefix))?;

        let (embed_q, unembed_out) = MultiLinear::load_mla_pair(
            weights,
            prefix,
            gs,
            bits,
            MlaPlaneDims {
                heads: config.num_attention_heads,
                kv_lora_rank: config.kv_lora_rank,
                qk_nope: config.qk_nope(),
                v_head: config.v_head(),
            },
        )?;
        let o_proj = UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), gs, bits)?;

        Ok(Self {
            q_proj,
            kv_a_proj_with_mqa,
            kv_a_layernorm: RMSNorm::new(kv_norm_weight, config.rms_norm_eps),
            embed_q,
            unembed_out,
            o_proj,
            num_heads: config.num_attention_heads as i32,
            qk_nope_head_dim: config.qk_nope() as i32,
            qk_rope_head_dim: config.qk_rope() as i32,
            q_head_dim: config.q_head_dim() as i32,
            _v_head_dim: config.v_head() as i32,
            kv_lora_rank: config.kv_lora_rank as i32,
            scale: (config.q_head_dim() as f32).powf(-0.5),
        })
    }
}

// KimiDeltaAttention - Linear Attention via GatedDeltaNet.
struct KimiDeltaAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    q_conv: ShortConv1d,
    k_conv: ShortConv1d,
    v_conv: ShortConv1d,
    f_a_proj: UnifiedLinear,
    f_b_proj: UnifiedLinear,
    b_proj: UnifiedLinear,
    g_a_proj: UnifiedLinear,
    g_b_proj: UnifiedLinear,
    a_log: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
    o_norm: RMSNorm,
    o_proj: UnifiedLinear,

    num_heads: i32,
    head_dim: i32,
    _projection_dim: i32,
    scale: f32,
}

impl KimiDeltaAttention {
    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: &mut KimiDeltaCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let t = shape[1];

        // Apply Q, K, V projections then ShortConv1d
        let q_proj = self.q_proj.forward(x);
        let k_proj = self.k_proj.forward(x);
        let v_proj = self.v_proj.forward(x);

        let (q_conv, q_state) = self
            .q_conv
            .forward(&q_proj, cache.q_conv_state.as_deref(), mask);
        let (k_conv, k_state) = self
            .k_conv
            .forward(&k_proj, cache.k_conv_state.as_deref(), mask);
        let (v_conv, v_state) = self
            .v_conv
            .forward(&v_proj, cache.v_conv_state.as_deref(), mask);

        // Update conv states in cache
        cache.q_conv_state = Some(q_state);
        cache.k_conv_state = Some(k_state);
        cache.v_conv_state = Some(v_state);

        // Reshape to per-head: [B, T, projection_dim] -> [B, T, num_heads, head_dim]
        let q = mlxcel_core::reshape(&q_conv, &[b, t, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k_conv, &[b, t, self.num_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v_conv, &[b, t, self.num_heads, self.head_dim]);

        // L2-normalize Q and K on the fused rms_norm kernel, with the
        // reference l2norm eps (mlx-lm `normalize_qk`).
        let inv_scale = self.scale;
        let (q, k) = normalize_qk(&q, &k, inv_scale, QK_L2NORM_EPS);

        // Compute gating logits
        let a_logits = self.f_b_proj.forward(&self.f_a_proj.forward(x));
        let a_logits = mlxcel_core::reshape(&a_logits, &[b, t, self.num_heads, self.head_dim]);
        let b_logits = self.b_proj.forward(x);
        let b_logits = mlxcel_core::reshape(&b_logits, &[b, t, self.num_heads]);

        // Reshape A_log and dt_bias for gated_delta_update
        let a_log = mlxcel_core::reshape(&self.a_log, &[self.num_heads, 1]);
        let dt_bias = mlxcel_core::reshape(&self.dt_bias, &[self.num_heads, self.head_dim]);

        // Run gated delta update
        let ssm_state = cache.ssm_state.as_deref();
        let (out, new_ssm_state) = gated_delta_update(
            &q, &k, &v, &a_logits, &b_logits, &a_log, &dt_bias, ssm_state, None,
        );

        // Update SSM state and advance cache
        cache.ssm_state = Some(new_ssm_state);
        cache.advance(t);

        // Output gating: o_norm(out) * sigmoid(gate)
        let gate = self.g_b_proj.forward(&self.g_a_proj.forward(x));
        let gate = mlxcel_core::reshape(&gate, &[b, t, self.num_heads, self.head_dim]);
        let out = mlxcel_core::reshape(&out, &[b, t, self.num_heads, self.head_dim]);
        let out_normed = self.o_norm.forward(&out);
        let gate_sig = mlxcel_core::sigmoid(&gate);
        let out = mlxcel_core::multiply(&out_normed, &gate_sig);
        let out = mlxcel_core::reshape(&out, &[b, t, -1]);

        self.o_proj.forward(&out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &KimiLinearConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let q_proj = UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), gs, bits)?;
        let k_proj = UnifiedLinear::from_weights(weights, &format!("{}.k_proj", prefix), gs, bits)?;
        let v_proj = UnifiedLinear::from_weights(weights, &format!("{}.v_proj", prefix), gs, bits)?;

        let q_conv = ShortConv1d::from_weights(weights, &format!("{}.q_conv", prefix), config)?;
        let k_conv = ShortConv1d::from_weights(weights, &format!("{}.k_conv", prefix), config)?;
        let v_conv = ShortConv1d::from_weights(weights, &format!("{}.v_conv", prefix), config)?;

        let f_a_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.f_a_proj", prefix), gs, bits)?;
        let f_b_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.f_b_proj", prefix), gs, bits)?;
        let b_proj = UnifiedLinear::from_weights(weights, &format!("{}.b_proj", prefix), gs, bits)?;
        let g_a_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.g_a_proj", prefix), gs, bits)?;
        let g_b_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.g_b_proj", prefix), gs, bits)?;

        let a_log = weights
            .get(&format!("{}.A_log", prefix))
            .map(|w| {
                let shape = mlxcel_core::array_shape(w);
                let total: i32 = shape.iter().product();
                mlxcel_core::reshape(w, &[total])
            })
            .ok_or_else(|| format!("Missing A_log: {}", prefix))?;

        let dt_bias = weights
            .get(&format!("{}.dt_bias", prefix))
            .map(|w| {
                let shape = mlxcel_core::array_shape(w);
                if shape.len() > 1 {
                    let total: i32 = shape.iter().product();
                    mlxcel_core::reshape(w, &[total])
                } else {
                    mlxcel_core::copy(w)
                }
            })
            .ok_or_else(|| format!("Missing dt_bias: {}", prefix))?;

        let o_norm_weight = weights
            .get(&format!("{}.o_norm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing o_norm weight: {}", prefix))?;

        let o_proj = UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), gs, bits)?;

        let num_heads = config.delta_num_heads() as i32;
        let head_dim = config.delta_head_dim() as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            q_conv,
            k_conv,
            v_conv,
            f_a_proj,
            f_b_proj,
            b_proj,
            g_a_proj,
            g_b_proj,
            a_log,
            dt_bias,
            o_norm: RMSNorm::new(o_norm_weight, config.rms_norm_eps),
            o_proj,
            num_heads,
            head_dim,
            _projection_dim: (config.delta_projection_dim()) as i32,
            scale: (config.delta_head_dim() as f32).powf(-0.5),
        })
    }
}

// MLP.
struct KimiMLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl KimiMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = silu(&self.gate_proj.forward(x));
        let up = self.up_proj.forward(x);
        let gated = mlxcel_core::multiply(&gate, &up);
        self.down_proj.forward(&gated)
    }

    fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.gate_proj", prefix),
                group_size,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.up_proj", prefix),
                group_size,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.down_proj", prefix),
                group_size,
                bits,
            )?,
        })
    }
}

// KimiSparseMoE.
struct KimiSparseMoE {
    gate: UnifiedLinear,
    switch_mlp: SwitchGLU,
    e_score_correction_bias: Option<UniquePtr<MlxArray>>,
    shared_experts: Option<KimiMLP>,
    num_experts_per_token: usize,
    _num_expert_group: usize,
    _topk_group: usize,
    routed_scaling_factor: f32,
    renormalize: bool,
    score_function: String,
}

impl KimiSparseMoE {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);
        let hidden_dim = orig_shape[orig_shape.len() - 1];

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, hidden_dim])
        } else {
            mlxcel_core::copy(x)
        };

        // Router scores
        let logits = self.gate.forward(&x_flat);

        // Compute scores based on activation function
        let scores = if self.score_function == "sigmoid" {
            mlxcel_core::sigmoid(&logits)
        } else {
            mlxcel_core::softmax(&logits, -1)
        };
        let orig_scores = mlxcel_core::copy(&scores);

        // Add bias if present
        let scores = if let Some(ref bias) = self.e_score_correction_bias {
            mlxcel_core::add(&scores, bias)
        } else {
            scores
        };

        // Top-k selection (simplified: assumes num_expert_group == 1)
        let k = self.num_experts_per_token as i32;
        let scores_shape = mlxcel_core::array_shape(&scores);
        let _n_experts = scores_shape[1];

        let neg_scores = mlxcel_core::negative(&scores);
        let indices = mlxcel_core::argpartition(&neg_scores, k - 1, -1);
        let topk_indices = mlxcel_core::slice(&indices, &[0, 0], &[scores_shape[0], k]);

        // Get original scores for top-k
        let mut topk_scores = mlxcel_core::take_along_axis(&orig_scores, &topk_indices, -1);

        // Renormalize
        if k > 1 && self.renormalize {
            let s_dtype = mlxcel_core::array_dtype(&topk_scores);
            let eps = mlxcel_core::full_f32(&[1], 1e-20, s_dtype);
            let sum = mlxcel_core::add(&mlxcel_core::sum_axis(&topk_scores, -1, true), &eps);
            topk_scores = mlxcel_core::divide(&topk_scores, &sum);
        }

        // Apply scaling factor
        if self.routed_scaling_factor != 1.0 {
            let scale = mlxcel_core::full_f32(
                &[1],
                self.routed_scaling_factor,
                mlxcel_core::array_dtype(&topk_scores),
            );
            topk_scores = mlxcel_core::multiply(&topk_scores, &scale);
        }

        // Expert computation
        let expert_out = self.switch_mlp.forward(&x_flat, &topk_indices);
        let mut y = crate::models::switch_layers::moe_weighted_sum(
            &expert_out,
            &topk_scores,
            mlxcel_core::array_dtype(&x_flat),
        );

        // Shared experts
        if let Some(ref shared) = self.shared_experts {
            let shared_y = shared.forward(&x_flat);
            y = mlxcel_core::add(&y, &shared_y);
        }

        // Reshape back
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&y, &orig_shape)
        } else {
            y
        }
    }

    fn from_weights(
        weights: &WeightMap,
        config: &KimiLinearConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        // MoE gate uses 8-bit quantization
        let gate = UnifiedLinear::from_weights(weights, &format!("{}.gate", prefix), 64, 8)?;

        let bank = format!("{prefix}.switch_mlp");
        let switch_mlp = SwitchGLU::from_weights(weights, &bank, gs, bits)?;
        switch_mlp.check_expert_count(&bank, config.num_experts)?;

        let e_score_correction_bias = weights
            .get(&format!("{}.e_score_correction_bias", prefix))
            .map(|w| mlxcel_core::copy(w));

        let shared_experts = if config.num_shared_experts > 0 {
            Some(KimiMLP::from_weights(
                weights,
                &format!("{}.shared_experts", prefix),
                gs,
                bits,
            )?)
        } else {
            None
        };

        Ok(Self {
            gate,
            switch_mlp,
            e_score_correction_bias,
            shared_experts,
            num_experts_per_token: config.num_experts_per_token,
            _num_expert_group: config.num_expert_group,
            _topk_group: config.topk_group,
            routed_scaling_factor: config.routed_scaling_factor,
            renormalize: config.moe_renormalize,
            score_function: config.moe_router_activation_func.clone(),
        })
    }
}

// MLP Variant.
enum MLPVariant {
    Dense(KimiMLP),
    MoE(KimiSparseMoE),
}

impl MLPVariant {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            MLPVariant::Dense(mlp) => mlp.forward(x),
            MLPVariant::MoE(moe) => moe.forward(x),
        }
    }
}

// Attention Variant.
enum AttentionVariant {
    MLA(KimiMLAAttention),
    Delta(KimiDeltaAttention),
}

// Decoder Layer.
struct KimiDecoderLayer {
    is_linear: bool,
    self_attn: AttentionVariant,
    mlp: MLPVariant,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl KimiDecoderLayer {
    fn forward(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        ssm_mask: Option<&MlxArray>,
        cache: &mut KimiLinearCache,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);

        let mask = if self.is_linear { ssm_mask } else { attn_mask };

        let r = match (&self.self_attn, cache) {
            (AttentionVariant::Delta(attn), KimiLinearCache::Delta(c)) => {
                attn.forward(&normed, mask, c)
            }
            (AttentionVariant::MLA(attn), KimiLinearCache::MLA(c)) => {
                attn.forward(&normed, mask, c)
            }
            _ => panic!("Cache type mismatch"),
        };

        let h = mlxcel_core::add(x, &r);
        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp_out)
    }

    fn forward_layer_state(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        ssm_mask: Option<&MlxArray>,
        state: &mut LayerState,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let mask = if self.is_linear { ssm_mask } else { attn_mask };
        let r = match (&self.self_attn, state) {
            (AttentionVariant::Delta(attn), LayerState::Recurrent(rec)) => {
                let mut cache = KimiDeltaCache {
                    q_conv_state: rec.take(KIMI_LINEAR_SLOTS[0]),
                    k_conv_state: rec.take(KIMI_LINEAR_SLOTS[1]),
                    v_conv_state: rec.take(KIMI_LINEAR_SLOTS[2]),
                    ssm_state: rec.take(KIMI_LINEAR_SLOTS[3]),
                    offset: rec.offset,
                };
                let out = attn.forward(&normed, mask, &mut cache);
                rec.put(KIMI_LINEAR_SLOTS[0], cache.q_conv_state);
                rec.put(KIMI_LINEAR_SLOTS[1], cache.k_conv_state);
                rec.put(KIMI_LINEAR_SLOTS[2], cache.v_conv_state);
                rec.put(KIMI_LINEAR_SLOTS[3], cache.ssm_state);
                rec.offset = cache.offset;
                out
            }
            (AttentionVariant::MLA(attn), LayerState::Kv(c)) => attn.forward(&normed, mask, c),
            (_, other) => panic!(
                "KimiLinear layer state mismatch: got {} storage",
                other.storage_name()
            ),
        };
        let h = mlxcel_core::add(x, &r);
        let mlp_out = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &mlp_out)
    }

    fn from_weights(
        weights: &WeightMap,
        config: &KimiLinearConfig,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);
        let is_linear = config.is_linear_layer(layer_idx);

        let self_attn = if is_linear {
            AttentionVariant::Delta(KimiDeltaAttention::from_weights(
                weights,
                config,
                &format!("{}.self_attn", prefix),
            )?)
        } else {
            AttentionVariant::MLA(KimiMLAAttention::from_weights(
                weights,
                config,
                &format!("{}.self_attn", prefix),
            )?)
        };

        let mlp = if config.is_moe_layer(layer_idx) {
            MLPVariant::MoE(KimiSparseMoE::from_weights(
                weights,
                config,
                &format!("{}.mlp", prefix),
            )?)
        } else {
            MLPVariant::Dense(KimiMLP::from_weights(
                weights,
                &format!("{}.mlp", prefix),
                config.group_size(),
                config.bits(),
            )?)
        };

        let input_norm = weights
            .get(&format!("{}.input_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing input_layernorm: {}", prefix))?;
        let post_norm = weights
            .get(&format!("{}.post_attention_layernorm.weight", prefix))
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| format!("Missing post_attention_layernorm: {}", prefix))?;

        Ok(Self {
            is_linear,
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm, config.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm, config.rms_norm_eps),
        })
    }
}

/// Decompose one MLA layer's `kv_b_proj.weight` into the dense per-head
/// `embed_q.weight` (`[num_heads, kv_lora_rank, qk_nope]`) and
/// `unembed_out.weight` (`[num_heads, v_head, kv_lora_rank]`) pair the
/// absorbed attention path multiplies with.
///
/// A no-op when `{attn_prefix}.kv_b_proj.weight` is absent (already
/// decomposed, or a checkpoint that ships the pair itself), which is what
/// makes the callers' sanitizers idempotent. An affine-quantized `kv_b_proj`
/// is dequantized first; a `.scales`-only plane is refused by name rather
/// than unwrapped (issue #1026), and the solved `(group_size, bits)` pair is
/// bounded before it reaches `dequantize` (issue #958). The tensor is then
/// cross-checked against the four config dimensions that index it, because
/// the reshape below aborts the process rather than returning on a mismatch.
///
/// Used by: KimiLinear, KimiK3, Raon1Mini, Raon1Nano, BailingMoeV3, Glm5Next
/// (`glm5_next_sanitize.rs`)
pub(crate) fn decompose_kv_b_proj(
    weights: &mut WeightMap,
    attn_prefix: &str,
    layer_idx: usize,
    num_heads: i32,
    qk_nope: i32,
    v_head: i32,
    kv_lora_rank: i32,
) -> Result<(), String> {
    let kv_b_key = format!("{}.kv_b_proj.weight", attn_prefix);
    if !weights.contains_key(&kv_b_key) {
        return Ok(());
    }
    let l = layer_idx;

    let is_quantized = weights.contains_key(&format!("{}.kv_b_proj.scales", attn_prefix));

    let v = if is_quantized {
        // Dequantize first
        let w = weights.remove(&kv_b_key).unwrap();
        let scales = weights
            .remove(&format!("{}.kv_b_proj.scales", attn_prefix))
            .unwrap();
        // `is_quantized` gates on `.scales` alone, and the
        // block-float modes (mxfp4 / nvfp4 / mxfp8) ship scales
        // with no zero points, so a block-float export satisfies
        // that gate and arrives here carrying no `.biases` plane.
        // The `.unwrap()` this replaces turned that into a panic
        // during sanitization, which in the server takes the
        // process down rather than rejecting one model load
        // (issue #1026). `dequantize` below is hardcoded
        // `"affine"` and so could not decompose such a plane in
        // any case; what this buys is a load error naming the key
        // that is missing.
        let biases_key = format!("{}.kv_b_proj.biases", attn_prefix);
        let biases = weights.remove(&biases_key).ok_or_else(|| {
            format!(
                "layer {l}: kv_b_proj has scales but no biases at key \
                 `{biases_key}`; the checkpoint may be corrupted or only \
                 partially converted"
            )
        })?;
        // Solve the packed pair from the shapes and bound it
        // before it reaches `dequantize`. The shared helper checks
        // each divisor before dividing: `kv_lora_rank` is a config
        // field and the scales axis is checkpoint data, so the naive
        // form panics on a zero divisor and overflows i32 on a large
        // packed axis, both before the bound could fire (issue #958).
        let (group_size, bits) = mlxcel_core::layers::infer_mla_quantization_params(
            &mlxcel_core::array_shape(&w),
            &mlxcel_core::array_shape(&scales),
            kv_lora_rank,
            &format!("{attn_prefix}.kv_b_proj"),
        )?;
        // dequantize throws on a non-uint32 packed plane, an uncatchable
        // abort; refuse it as a load error instead (issue #4119).
        mlxcel_core::layers::check_packed_weight_dtype(
            &format!("{attn_prefix}.kv_b_proj.weight"),
            mlxcel_core::array_dtype(&w),
        )?;
        unsafe {
            mlxcel_core::dequantize(
                &w,
                &scales,
                &*biases as *const _,
                group_size,
                bits,
                "affine",
            )
        }
    } else {
        weights.remove(&kv_b_key).unwrap()
    };

    // Cross-check the tensor against the config before the reshape below.
    // `reshape` is infallible on the Rust side: MLX throws when the element
    // count does not divide by the requested shape, and that throw crosses the
    // cxx bridge as an abort during weight sanitization rather than a load
    // error. Every operand here is untrusted -- `kv_b_proj` is checkpoint data
    // and the four dimensions come from `config.json` -- so a `text_config`
    // paired with the wrong checkpoint, or a hand-edited head count, takes the
    // process down with no key to name unless it is refused here. A width that
    // divides but disagrees with `kv_lora_rank` is just as bad: it survives
    // sanitize and aborts inside the absorbed MLA matmul on the first forward
    // pass instead.
    let v_shape = mlxcel_core::array_shape(&v);
    let rows = i64::from(num_heads) * (i64::from(qk_nope) + i64::from(v_head));
    let expected = rows * i64::from(kv_lora_rank);
    let numel: i64 = v_shape.iter().map(|&d| i64::from(d)).product();
    if num_heads < 1 || qk_nope < 1 || v_head < 1 || kv_lora_rank < 1 || numel != expected {
        return Err(format!(
            "layer {l}: {kv_b_key} holds {numel} entries with shape {v_shape:?}, but the config \
             describes num_attention_heads * (qk_nope_head_dim + v_head_dim) * kv_lora_rank = \
             {num_heads} * ({qk_nope} + {v_head}) * {kv_lora_rank} = {expected}"
        ));
    }

    // Reshape to [num_heads, qk_nope + v_head, kv_lora_rank]
    let v = mlxcel_core::reshape(&v, &[num_heads, qk_nope + v_head, -1]);

    // Split: wk = v[:, :qk_nope, :].swapaxes(-1, -2), wv = v[:, qk_nope:, :]
    // Note: MLX slice stop=-1 means dim_size-1 (excludes last), not "to end"
    let v_last_dim = mlxcel_core::array_shape(&v)[2];
    let wk = mlxcel_core::slice(&v, &[0, 0, 0], &[num_heads, qk_nope, v_last_dim]);
    let wk = mlxcel_core::swap_axes(&wk, -1, -2); // [num_heads, kv_lora_rank, qk_nope]
    let wv = mlxcel_core::slice(
        &v,
        &[0, qk_nope, 0],
        &[num_heads, qk_nope + v_head, v_last_dim],
    );

    // Store as dense MultiLinear weights (no re-quantization)
    weights.insert(format!("{}.embed_q.weight", attn_prefix), wk);
    weights.insert(format!("{}.unembed_out.weight", attn_prefix), wv);
    Ok(())
}

// KimiLinear Model.
pub struct KimiLinearModel {
    pub embed_tokens: UnifiedEmbedding,
    layers: Vec<KimiDecoderLayer>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub tie_word_embeddings: bool,
    _ssm_layer_idx: usize,
    /// Mixed layer state of the id-less single-sequence run. Scheduler
    /// sequences keep their layer state in the cache pool (issue #3327).
    fallback: RefCell<Vec<LayerState>>,
    /// Resolved per-layer KV cache modes, injected by the generator or the
    /// scheduler through [`LanguageModel::set_kv_cache_layer_modes`]. Only
    /// the MLA layers read it (#3162).
    kv_cache_layer_modes: KvCacheLayerModes,
    eos_token_ids: Vec<i32>,
}

impl KimiLinearModel {
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KimiLinearCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    /// Every layer advances its attention or recurrent state over the whole
    /// input either way.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KimiLinearCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            self.layers.len(),
            "KimiLinear cache cardinality must match layer count"
        );

        let mut h = self.embed_tokens.forward(input_ids);

        // No mask arrays. A multi-token MLA step runs MLX's causal mode inside
        // the rope-folded attention, over the live window the layer's cache
        // returns (#3099); the KDA layers process every token, and their mask
        // only exists for variable-length batches.
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, None, None, cache);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);

        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn make_kimi_caches(&self) -> Vec<KimiLinearCache> {
        make_kimi_caches_from_layers(&self.layers, &self.kv_cache_layer_modes)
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
                    LayerState::Recurrent(RecurrentState::with_slots(&KIMI_LINEAR_SLOTS))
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
                "KimiLinear forward: row {row_idx} holds {} layers, model has {}",
                row.len(),
                self.layers.len()
            ));
        }
        for (layer_idx, (state, layer)) in row.iter().zip(&self.layers).enumerate() {
            let expected = Self::layer_kind(layer.is_linear);
            if !state.matches_kind(&expected) {
                return Err(format!(
                    "KimiLinear forward: row {row_idx}, layer {layer_idx} holds {} storage, expected {expected:?}",
                    state.storage_name()
                ));
            }
        }
        Ok(())
    }

    fn forward_rows_layer_state(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        assert_eq!(
            caches.len(),
            self.layers.len(),
            "KimiLinear cache cardinality must match layer count"
        );
        let mut h = self.embed_tokens.forward(input_ids);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward_layer_state(&h, None, None, cache);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    fn stack_delta_from_recurrent(rows: &[&RecurrentState]) -> Option<KimiDeltaCache> {
        if !super::recurrent_batch::recurrent_slots_uniform(rows, &KIMI_LINEAR_SLOTS) {
            return None;
        }
        let stack = |slot: &str| {
            super::recurrent_batch::stack_optional_rows(
                &rows.iter().map(|state| state.get(slot)).collect::<Vec<_>>(),
            )
            .into_option()
        };
        Some(KimiDeltaCache {
            q_conv_state: stack(KIMI_LINEAR_SLOTS[0]),
            k_conv_state: stack(KIMI_LINEAR_SLOTS[1]),
            v_conv_state: stack(KIMI_LINEAR_SLOTS[2]),
            ssm_state: stack(KIMI_LINEAR_SLOTS[3]),
            offset: 0,
        })
    }

    fn split_delta_into_recurrent(state: &KimiDeltaCache, rows: &mut [&mut RecurrentState]) {
        let batch = rows.len();
        let split = |field: &Option<UniquePtr<MlxArray>>| match field {
            Some(field) => super::recurrent_batch::split_rows(field, batch)
                .into_iter()
                .map(Some)
                .collect::<Vec<_>>(),
            None => (0..batch).map(|_| None).collect(),
        };
        let qs = split(&state.q_conv_state);
        let ks = split(&state.k_conv_state);
        let vs = split(&state.v_conv_state);
        let ssms = split(&state.ssm_state);
        for ((((row, q), k), v), ssm) in rows.iter_mut().zip(qs).zip(ks).zip(vs).zip(ssms) {
            row.put(KIMI_LINEAR_SLOTS[0], q);
            row.put(KIMI_LINEAR_SLOTS[1], k);
            row.put(KIMI_LINEAR_SLOTS[2], v);
            row.put(KIMI_LINEAR_SLOTS[3], ssm);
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
                super::recurrent_batch::recurrent_slots_uniform(&states, &KIMI_LINEAR_SLOTS)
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
                self.forward_rows_layer_state(&input, state, None)
            })
            .collect();
        mlxcel_core::concatenate_many(
            &outputs.iter().map(|output| &**output).collect::<Vec<_>>(),
            0,
        )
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
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_layernorm.forward(&h);
            let output = match &layer.self_attn {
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
                        .expect("preflighted Kimi delta states");
                    let output = attn.forward(&normed, None, &mut stacked);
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
                AttentionVariant::MLA(attn) => {
                    let mut caches: Vec<_> = rows
                        .iter_mut()
                        .map(|row| {
                            row[layer_idx]
                                .as_kv_mut()
                                .expect("preflighted MLA layer state")
                        })
                        .collect();
                    attn.forward_batched_decode(&normed, &mut caches)
                }
            };
            h = mlxcel_core::add(&h, &output);
            let mlp = layer
                .mlp
                .forward(&layer.post_attention_layernorm.forward(&h));
            h = mlxcel_core::add(&h, &mlp);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, KimiLinearConfig), String> {
        let model_dir = model_dir.as_ref();

        tracing::info!("[KimiLinear] Loading config...");
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: KimiLinearConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let n_linear = (0..config.num_hidden_layers)
            .filter(|&i| config.is_linear_layer(i))
            .count();
        let n_moe = (0..config.num_hidden_layers)
            .filter(|&i| config.is_moe_layer(i))
            .count();
        tracing::info!(
            "[KimiLinear] Config loaded: {} layers ({} MLA, {} delta, {} MoE)",
            config.num_hidden_layers,
            config.num_hidden_layers - n_linear,
            n_linear,
            n_moe
        );

        tracing::info!("[KimiLinear] Loading weights...");
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let weights = Self::sanitize_weights(weights, &config)?;

        tracing::info!("[KimiLinear] Building model...");
        let mut model = Self::from_weights(&weights, &config)?;
        model.set_eos_token_ids(crate::loading::read_eos_token_ids(model_dir));

        tracing::info!("[KimiLinear] Model loaded successfully");
        Ok((model, config))
    }

    pub fn sanitize_weights(
        mut weights: WeightMap,
        config: &KimiLinearConfig,
    ) -> Result<WeightMap, String> {
        // Remove mtp weights
        let mtp_keys: Vec<String> = weights
            .keys()
            .filter(|k| k.starts_with("model.mtp"))
            .cloned()
            .collect();
        for k in mtp_keys {
            weights.remove(&k);
        }

        // Remove lm_head if tied
        if config.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }

        // MoE weight stacking
        for l in 0..config.num_hidden_layers {
            if !config.is_moe_layer(l) {
                continue;
            }

            let src_prefix = format!("model.layers.{}.block_sparse_moe", l);
            let dst_prefix = format!("model.layers.{}.mlp", l);

            // Stack expert weights: w1->gate_proj, w2->down_proj, w3->up_proj
            for (src, dst) in [("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")] {
                let mut expert_weights: Vec<UniquePtr<MlxArray>> = Vec::new();
                let mut expert_scales: Vec<UniquePtr<MlxArray>> = Vec::new();
                let mut expert_biases: Vec<UniquePtr<MlxArray>> = Vec::new();

                let mut e = 0;
                while let Some(w) =
                    weights.remove(&format!("{}.experts.{}.{}.weight", src_prefix, e, src))
                {
                    expert_weights.push(w);
                    if let Some(s) =
                        weights.remove(&format!("{}.experts.{}.{}.scales", src_prefix, e, src))
                    {
                        expert_scales.push(s);
                    }
                    if let Some(b) =
                        weights.remove(&format!("{}.experts.{}.{}.biases", src_prefix, e, src))
                    {
                        expert_biases.push(b);
                    }
                    e += 1;
                }

                if !expert_weights.is_empty() {
                    let stacked = stack_arrays(&expert_weights, 0);
                    weights.insert(format!("{}.switch_mlp.{}.weight", dst_prefix, dst), stacked);
                    if !expert_scales.is_empty() {
                        weights.insert(
                            format!("{}.switch_mlp.{}.scales", dst_prefix, dst),
                            stack_arrays(&expert_scales, 0),
                        );
                    }
                    if !expert_biases.is_empty() {
                        weights.insert(
                            format!("{}.switch_mlp.{}.biases", dst_prefix, dst),
                            stack_arrays(&expert_biases, 0),
                        );
                    }
                }
            }

            // Rename shared experts
            for name in ["gate_proj", "up_proj", "down_proj"] {
                let src_key = format!("{}.shared_experts.{}.weight", src_prefix, name);
                if let Some(w) = weights.remove(&src_key) {
                    weights.insert(format!("{}.shared_experts.{}.weight", dst_prefix, name), w);
                }
                // Also handle quantized shared experts
                for suffix in ["scales", "biases"] {
                    let src_key = format!("{}.shared_experts.{}.{}", src_prefix, name, suffix);
                    if let Some(w) = weights.remove(&src_key) {
                        weights.insert(
                            format!("{}.shared_experts.{}.{}", dst_prefix, name, suffix),
                            w,
                        );
                    }
                }
            }

            // Rename gate
            let gate_key = format!("{}.gate.weight", src_prefix);
            if let Some(w) = weights.remove(&gate_key) {
                weights.insert(format!("{}.gate.weight", dst_prefix), w);
            }
            for suffix in ["scales", "biases"] {
                let src_key = format!("{}.gate.{}", src_prefix, suffix);
                if let Some(w) = weights.remove(&src_key) {
                    weights.insert(format!("{}.gate.{}", dst_prefix, suffix), w);
                }
            }

            // Rename e_score_correction_bias
            let bias_key = format!("{}.gate.e_score_correction_bias", src_prefix);
            if let Some(w) = weights.remove(&bias_key) {
                weights.insert(format!("{}.e_score_correction_bias", dst_prefix), w);
            }
        }

        // Conv1d weight sanitization for delta attention layers
        for l in 0..config.num_hidden_layers {
            if !config.is_linear_layer(l) {
                continue;
            }

            let attn_prefix = format!("model.layers.{}.self_attn", l);

            // Rename q_conv1d -> q_conv, k_conv1d -> k_conv, v_conv1d -> v_conv
            for (src_name, dst_name) in [
                ("q_conv1d", "q_conv"),
                ("k_conv1d", "k_conv"),
                ("v_conv1d", "v_conv"),
            ] {
                let src_key = format!("{}.{}.weight", attn_prefix, src_name);
                if let Some(w) = weights.remove(&src_key) {
                    let shape = mlxcel_core::array_shape(&w);
                    let w = if shape.len() == 3 {
                        mlxcel_core::swap_axes(&w, 1, 2) // moveaxis(2, 1)
                    } else {
                        w
                    };
                    weights.insert(format!("{}.{}.conv.weight", attn_prefix, dst_name), w);
                }
            }

            // Flatten dt_bias if needed
            let dt_key = format!("{}.dt_bias", attn_prefix);
            if let Some(w) = weights.get(&dt_key) {
                let shape = mlxcel_core::array_shape(w);
                if shape.len() > 1 {
                    let total: i32 = shape.iter().product();
                    let w = mlxcel_core::reshape(w, &[total]);
                    weights.insert(dt_key, w);
                }
            }
        }

        // kv_b_proj decomposition for MLA layers
        for l in 0..config.num_hidden_layers {
            if config.is_linear_layer(l) {
                continue;
            }

            let attn_prefix = format!("model.layers.{}.self_attn", l);
            decompose_kv_b_proj(
                &mut weights,
                &attn_prefix,
                l,
                config.num_attention_heads as i32,
                config.qk_nope() as i32,
                config.v_head() as i32,
                config.kv_lora_rank as i32,
            )?;
        }

        Ok(weights)
    }

    pub fn from_weights(weights: &WeightMap, config: &KimiLinearConfig) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(KimiDecoderLayer::from_weights(weights, config, i)?);
        }

        let norm_weight = weights
            .get("model.norm.weight")
            .map(|w| mlxcel_core::copy(w))
            .ok_or_else(|| "Missing model.norm.weight".to_string())?;

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(weights, "lm_head", gs, bits)?)
        };

        // Find representative layer indices for mask computation
        let kda_layers = &config.linear_attn_config.kda_layers;
        let ssm_layer_idx = if !kda_layers.is_empty() {
            kda_layers[0] - 1 // Convert from 1-indexed
        } else {
            0
        };
        let kv_cache_layer_modes = KvCacheLayerModes::new();
        let fallback: Vec<LayerState> = layers
            .iter()
            .map(|layer| {
                if layer.is_linear {
                    LayerState::Recurrent(RecurrentState::with_slots(&KIMI_LINEAR_SLOTS))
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
            _ssm_layer_idx: ssm_layer_idx,
            fallback: RefCell::new(fallback),
            kv_cache_layer_modes,
            eos_token_ids,
        })
    }

    pub(crate) fn set_eos_token_ids(&mut self, eos_token_ids: Vec<i32>) {
        if !eos_token_ids.is_empty() {
            self.eos_token_ids = eos_token_ids;
        }
    }

    fn refuse_sequence_id(seq_id: SequenceId) -> ! {
        panic!(
            "Kimi Linear state is scheduler-owned: sequence {seq_id} must be forwarded through \
             forward_layer_state with its pool layer state"
        )
    }

    fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_for_sequence(input_ids, seq_id, None)
    }

    /// [`Self::forward_for_sequence`] for every position or for `row` alone.
    fn forward_rows_for_sequence(
        &self,
        input_ids: &MlxArray,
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
        self.forward_rows_layer_state(input_ids, &mut caches, row)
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

/// The `kimi_linear` family tag and hybrid snapshot encoding (issue #3327).
pub(crate) const KIMI_LINEAR_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec =
    LayerStateSnapshotSpec {
        family: "kimi_linear",
        label: "Kimi Linear",
        encoding: LayerStateEncoding::Hybrid,
    };

// LanguageModel trait implementation.
impl LanguageModel for KimiLinearModel {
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
        Some(KIMI_LINEAR_LAYER_STATE_SNAPSHOT)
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
        false // Padding tokens corrupt DeltaCache recurrent state
    }

    /// Prefill through the cache-less [`LanguageModel::forward`] entry point
    /// runs in one pass for this family.
    ///
    /// [`Self::forward_for_sequence`] treats a multi-token forward carrying no
    /// sequence id as the start of a prompt and resets the fallback Delta and
    /// MLA state, which keeps unrelated no-ID prompts isolated.
    fn supports_chunked_prefill(&self) -> bool {
        false
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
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
                "KimiLinear forward: input shape {shape:?} does not match {} state rows",
                rows.len()
            ));
        }
        for (row_idx, row) in rows.iter().enumerate() {
            self.check_state_row(row_idx, row)?;
        }
        if let [state] = rows {
            return Ok(self.forward_rows_layer_state(request.input_ids, state, request.last_pos));
        }
        if request.last_pos.is_some() {
            return Err("KimiLinear forward: a multi-row batch returns every position".to_string());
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
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_rows_for_sequence(input_ids, seq_id, Some(last_pos)))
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
        assert_eq!(shape.len(), 2, "KimiLinear batched input must be rank 2");
        assert_eq!(
            shape[0] as usize,
            batch_caches.len(),
            "KimiLinear input/cache row mismatch"
        );
        if let Some(ids) = seq_ids {
            assert_eq!(
                ids.len(),
                batch_caches.len(),
                "KimiLinear requires one sequence id per batch row"
            );
            let mut unique = std::collections::HashSet::with_capacity(ids.len());
            for &id in ids {
                assert!(
                    unique.insert(id),
                    "KimiLinear batched decode: duplicate sequence {id}"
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
#[path = "kimi_linear_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "kimi_linear_latent_tests.rs"]
mod latent_tests;

#[cfg(test)]
#[path = "kimi_linear_plane_dims_tests.rs"]
mod plane_dims_tests;
