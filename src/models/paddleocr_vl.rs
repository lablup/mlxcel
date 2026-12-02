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

//! PaddleOCR-VL language model (ERNIE-4.5 decoder + MRoPE).
//!
//! PaddleOCR-VL pairs a NaViT dynamic-resolution vision encoder with a
//! lightweight ERNIE-4.5 text decoder. The decoder is architecturally the
//! ERNIE-4.5 dense stack (RMSNorm pre-norm, SwiGLU MLP, GQA attention with an
//! optional `head_dim` override and optional projection bias), but its position
//! encoding is Multi-dimensional RoPE (MRoPE) driven by 3D `[T, H, W]` position
//! ids so vision tokens carry spatial structure, exactly like Qwen2-VL.
//!
//! Reuses [`crate::models::qwen_mrope_state::MRopeState`] for per-sequence
//! MRoPE delta tracking so batched server requests do not leak positions.
//!
//! Reference: mlx-vlm `paddleocr_vl/language.py` (`PaddleOCRModel`,
//! `apply_multimodal_rotary_pos_emb` with `style="sectioned_half_split"`).

use crate::models::qwen_mrope_state::{
    MRopeState, concatenate_scattered, decode_offsets, scatter_group_logits, select_cache_rows,
    take_rows,
};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode_with_ids};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

// Config.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct PaddleOcrTextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    pub vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub use_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
}

mlxcel_core::impl_rope_lifting_deserialize!(PaddleOcrTextConfig);

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(default)]
    pub mrope_section: Vec<i32>,
    #[serde(rename = "type", default)]
    pub scaling_type: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    #[serde(default = "default_group_size")]
    pub group_size: i32,
    #[serde(default = "default_bits")]
    pub bits: i32,
}

fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    500000.0
}
fn default_group_size() -> i32 {
    64
}
fn default_bits() -> i32 {
    4
}

impl PaddleOcrTextConfig {
    fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(0)
    }
    fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(0)
    }
    fn mrope_section(&self) -> Vec<i32> {
        self.rope_scaling
            .as_ref()
            .map(|rs| rs.mrope_section.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| vec![16, 24, 24])
    }
}

// MRoPE (sectioned half-split), mirrors the proven Qwen2-VL implementation.
struct MRoPE {
    inv_freq: Vec<f32>,
    mrope_section: Vec<i32>,
}

impl MRoPE {
    fn new(dim: usize, base: f32, mrope_section: Vec<i32>) -> Self {
        let mut inv_freq = Vec::with_capacity(dim / 2);
        for i in (0..dim).step_by(2) {
            inv_freq.push(1.0 / base.powf(i as f32 / dim as f32));
        }
        Self {
            inv_freq,
            mrope_section,
        }
    }

    /// position_ids: `[3, batch, seq_len]` (or `[batch, seq_len]` broadcast to 3).
    /// Returns (cos, sin), each `[batch, seq_len, head_dim]`.
    fn forward(&self, position_ids: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let pos_shape = mlxcel_core::array_shape(position_ids);
        let position_ids_3d = if pos_shape.len() == 2 {
            let expanded = mlxcel_core::expand_dims(position_ids, 0);
            mlxcel_core::broadcast_to(&expanded, &[3, pos_shape[0], pos_shape[1]])
        } else {
            mlxcel_core::copy(position_ids)
        };

        let pos_shape = mlxcel_core::array_shape(&position_ids_3d);
        let batch = pos_shape[1];
        let seq_len = pos_shape[2];
        let half_dim = self.inv_freq.len() as i32;

        let inv_freq_arr = mlxcel_core::from_slice_f32(&self.inv_freq, &[half_dim]);
        let inv_freq_arr = mlxcel_core::astype(&inv_freq_arr, mlxcel_core::dtype::FLOAT32);
        let inv_freq_4d = mlxcel_core::reshape(&inv_freq_arr, &[1, 1, half_dim, 1]);
        let inv_freq_4d = mlxcel_core::broadcast_to(&inv_freq_4d, &[3, batch, half_dim, 1]);

        let pos_expanded = mlxcel_core::reshape(&position_ids_3d, &[3, batch, 1, seq_len]);
        let pos_expanded = mlxcel_core::astype(&pos_expanded, mlxcel_core::dtype::FLOAT32);

        let freqs = mlxcel_core::matmul(&inv_freq_4d, &pos_expanded);
        let freqs = mlxcel_core::transpose_axes(&freqs, &[0, 1, 3, 2]);

        let freqs = self.apply_mrope(&freqs);
        let emb = mlxcel_core::concatenate(&freqs, &freqs, -1);

        let cos = mlxcel_core::cos(&emb);
        let sin = mlxcel_core::sin(&emb);
        (cos, sin)
    }

    /// freqs: `[3, batch, seq_len, half_dim]` -> `[batch, seq_len, half_dim]`.
    fn apply_mrope(&self, freqs: &MlxArray) -> UniquePtr<MlxArray> {
        let freqs_shape = mlxcel_core::array_shape(freqs);
        let batch = freqs_shape[1];
        let seq_len = freqs_shape[2];
        let half_dim = freqs_shape[3];

        let mut result = mlxcel_core::slice(freqs, &[0, 0, 0, 0], &[1, batch, seq_len, half_dim]);
        result = mlxcel_core::squeeze_axis(&result, 0);

        let mut offset = self.mrope_section[0];
        for (dim_idx, &length) in self.mrope_section[1..].iter().enumerate() {
            let src_dim = dim_idx as i32 + 1; // H=1, W=2
            let end = offset + length;
            let section = mlxcel_core::slice(
                freqs,
                &[src_dim, 0, 0, offset],
                &[src_dim + 1, batch, seq_len, end],
            );
            let section = mlxcel_core::squeeze_axis(&section, 0);
            // `slice_update` is functional; capture the return or the H/W
            // sections are silently dropped and every dim keeps the temporal
            // frequencies (issue #650).
            result = mlxcel_core::slice_update(
                &result,
                &section,
                &[0, 0, offset],
                &[batch, seq_len, end],
            );
            offset = end;
        }
        result
    }
}

/// Apply MRoPE to Q and K. q, k: `[batch, heads, seq, head_dim]`;
/// cos, sin: `[batch, seq, head_dim]`.
fn apply_multimodal_rotary_pos_emb(
    q: &MlxArray,
    k: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let cos = mlxcel_core::expand_dims(cos, 1);
    let sin = mlxcel_core::expand_dims(sin, 1);

    let q_embed = {
        let t1 = mlxcel_core::multiply(q, &cos);
        let r = rotate_half(q);
        let t2 = mlxcel_core::multiply(&r, &sin);
        mlxcel_core::add(&t1, &t2)
    };
    let k_embed = {
        let t1 = mlxcel_core::multiply(k, &cos);
        let r = rotate_half(k);
        let t2 = mlxcel_core::multiply(&r, &sin);
        mlxcel_core::add(&t1, &t2)
    };

    // Restore the input dtype. `cos` and `sin` are built in f32 (the MRoPE table
    // widens `inv_freq` and the position ids on purpose), so these multiplies
    // promote a half-precision `q`/`k` and the rotated result would leave this
    // function as f32, carry through the attention and the output projection,
    // and make every later layer promote its own weight to match. Same
    // invariant as lablup/mlxcel#1709: hand back the dtype you were given.
    //
    // Unlike the Qwen-VL families there is no text-only fast path here, so this
    // ran on every decode step whether or not an image was present. That is why
    // mlxcel measured the same decode rate with and without an image while
    // mlx-vlm was 2.4x faster on both.
    let q_embed = mlxcel_core::astype(&q_embed, mlxcel_core::array_dtype(q));
    let k_embed = mlxcel_core::astype(&k_embed, mlxcel_core::array_dtype(k));

    (q_embed, k_embed)
}

fn rotate_half(x: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(x);
    let half = shape[shape.len() - 1] / 2;
    let ndim = shape.len();

    let mut starts = vec![0i32; ndim];
    let mut stops = shape.clone();
    stops[ndim - 1] = half;
    let x1 = mlxcel_core::slice(x, &starts, &stops);

    starts[ndim - 1] = half;
    stops[ndim - 1] = shape[ndim - 1];
    let x2 = mlxcel_core::slice(x, &starts, &stops);

    let neg_x2 = mlxcel_core::negative(&x2);
    mlxcel_core::concatenate(&neg_x2, &x1, ndim as i32 - 1)
}

// Attention (ERNIE-4.5 projections + MRoPE).
struct Attention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    mrope: MRoPE,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_base: f32,
}

impl mlxcel_core::batched_decode::SplitAttention for Attention {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttentionShape {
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
}

struct PaddleOcrMropeAttention<'a> {
    attention: &'a Attention,
    cos: &'a MlxArray,
    sin: &'a MlxArray,
}

impl mlxcel_core::batched_decode::SplitAttention for PaddleOcrMropeAttention<'_> {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttention::split_shape(self.attention)
    }

    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        _offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        apply_multimodal_rotary_pos_emb(q, k, self.cos, self.sin)
    }
}

impl Attention {
    fn from_weights(
        weights: &WeightMap,
        config: &PaddleOcrTextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();
        let q_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.self_attn.q_proj"), gs, bits)?;
        let k_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.self_attn.k_proj"), gs, bits)?;
        let v_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.self_attn.v_proj"), gs, bits)?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{prefix}.self_attn.o_proj"), gs, bits)?;

        let head_dim = config.head_dim();
        let mrope = MRoPE::new(head_dim, config.rope_theta, config.mrope_section());

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            mrope,
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_kv_heads() as i32,
            head_dim: head_dim as i32,
            scale: (head_dim as f32).powf(-0.5),
            rope_base: config.rope_theta,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let (cos, sin) = self.mrope.forward(position_ids);
        let (q, k) = apply_multimodal_rotary_pos_emb(&q, &k, &cos, &sin);

        let (k, v) = cache.update_and_fetch(k, v);

        // K and V stay GQA-shaped: the fused SDPA below broadcasts KV heads
        // internally, so expanding them here only writes an n_rep-sized copy of
        // the whole live cache on every decode step (#1686).

        let output = if let Some(m) = mask {
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &k,
                    &v,
                    self.scale,
                    m as *const MlxArray,
                    0.0,
                    0,
                )
            }
        } else if l > 1 {
            // A mask-less multi-token forward is a single-row prefill whose
            // causality MLX's causal mode supplies (`prefill_causal_mask`,
            // #3072).
            mlxcel_core::maskless_prefill_attention(&q, &k, &v, self.scale, 0)
        } else {
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &k,
                    &v,
                    self.scale,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            }
        };

        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        self.o_proj.forward(&output)
    }
}

// MLP (SwiGLU).
struct MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl MLP {
    fn from_weights(
        weights: &WeightMap,
        config: &PaddleOcrTextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.mlp.gate_proj"),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.mlp.up_proj"),
                gs,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.mlp.down_proj"),
                gs,
                bits,
            )?,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Decoder layer.
struct DecoderLayer {
    attn: Attention,
    mlp: MLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        config: &PaddleOcrTextConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            attn: Attention::from_weights(weights, config, prefix)?,
            mlp: MLP::from_weights(weights, config, prefix)?,
            input_layernorm: load_rms_norm(
                weights,
                &format!("{prefix}.input_layernorm"),
                config.rms_norm_eps,
            )?,
            post_attention_layernorm: load_rms_norm(
                weights,
                &format!("{prefix}.post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        position_ids: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let r = self
            .attn
            .forward(&self.input_layernorm.forward(x), cache, mask, position_ids);
        let h = mlxcel_core::add(x, &r);
        let r = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &r)
    }

    fn forward_batched<A: mlxcel_core::batched_decode::SplitAttention + ?Sized>(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
        attention: &A,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.attn.q_proj.forward(&normed);
        let k = self.attn.k_proj.forward(&normed);
        let v = self.attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches,
            seq_len,
            0,
            "PaddleOCR-VL",
            layer_idx,
        );
        let attn_out = mlxcel_core::batched_decode::forward_split_attention(
            attention, &q, &k, &v, caches, &metadata, mask,
        );
        let attn_out = self.attn.o_proj.forward(&attn_out);
        let h = mlxcel_core::add(x, &attn_out);
        let r = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &r)
    }
}

fn load_rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    let key = format!("{prefix}.weight");
    let weight = weights
        .get(&key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {key}"))?;
    Ok(RMSNorm::new(weight, eps))
}

// Full language model.
pub struct PaddleOcrTextModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: UnifiedLinear,
    eos_token_ids: Vec<i32>,
    mrope_state: MRopeState,
}

impl PaddleOcrTextModel {
    pub fn from_weights(weights: &WeightMap, config: &PaddleOcrTextConfig) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::from_weights(
                weights,
                config,
                &format!("model.layers.{i}"),
            )?);
        }

        let norm = load_rms_norm(weights, "model.norm", config.rms_norm_eps)?;

        let lm_head = if config.tie_word_embeddings {
            UnifiedLinear::from_weights(weights, "model.embed_tokens", gs, bits)?
        } else {
            UnifiedLinear::from_weights(weights, "lm_head", gs, bits)?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids: vec![2],
            mrope_state: MRopeState::new(),
        })
    }

    /// Store MRoPE state for the legacy/non-server caller (CLI generate and the
    /// vision wrapper before a `SequenceId` is plumbed).
    pub fn set_mrope_state(&self, position_ids: UniquePtr<MlxArray>, rope_deltas: i32) {
        self.mrope_state.set_fallback(position_ids, rope_deltas);
    }

    /// Store MRoPE state for a specific server sequence.
    pub fn set_mrope_state_for_sequence(
        &self,
        seq_id: SequenceId,
        position_ids: UniquePtr<MlxArray>,
        rope_deltas: i32,
    ) {
        self.mrope_state
            .set_for_sequence(seq_id, position_ids, rope_deltas);
    }

    /// Clear the legacy/fallback MRoPE state (new image/video).
    pub fn clear_mrope_state(&self) {
        self.mrope_state.clear_fallback();
    }

    /// Drop a server sequence's MRoPE entry.
    pub fn release_mrope_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.release_sequence(seq_id);
    }

    /// Move the fallback slot into the per-sequence map under `seq_id`.
    pub fn bind_mrope_state_to_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.bind_fallback_to_sequence(seq_id);
    }

    /// Remove and return the per-sequence MRoPE entry under `seq_id` without
    /// dropping its position-id tensor. Used by the server preemption path so
    /// the entry survives the eviction and is reinstalled under the new id.
    pub(crate) fn take_mrope_entry(
        &self,
        seq_id: SequenceId,
    ) -> Option<crate::models::qwen_mrope_state::MRopeEntry> {
        self.mrope_state.take_for_sequence(seq_id)
    }

    /// Re-install a previously taken MRoPE entry under a (possibly new)
    /// `seq_id`. Used to rebind state across preemption.
    pub(crate) fn install_mrope_entry(
        &self,
        seq_id: SequenceId,
        entry: crate::models::qwen_mrope_state::MRopeEntry,
    ) {
        self.mrope_state.bind_for_sequence(seq_id, entry);
    }

    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, caches, mask, None)
    }

    pub(crate) fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_for_sequence(input_ids, input_embeddings, caches, mask, seq_id, None)
    }

    /// [`Self::forward_for_sequence`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070).
    pub(crate) fn forward_rows_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = if let Some(embeds) = input_embeddings {
            mlxcel_core::copy(embeds)
        } else {
            self.embed_tokens.forward(input_ids)
        };

        let ids_shape = mlxcel_core::array_shape(input_ids);
        let batch = ids_shape[0];
        let seq_len = ids_shape[1];
        let cache_offset = caches[0].offset;

        let position_ids = self.mrope_state.with_entry(seq_id, |entry| {
            if let Some(ref stored_pos) = entry.position_ids {
                let pos_shape = mlxcel_core::array_shape(stored_pos);
                if pos_shape.len() == 3
                    && pos_shape[1] == batch
                    && pos_shape[2] >= cache_offset + seq_len
                {
                    return mlxcel_core::slice(
                        stored_pos,
                        &[0, 0, cache_offset],
                        &[pos_shape[0], pos_shape[1], cache_offset + seq_len],
                    );
                }
                Self::compute_position_ids_with_delta(
                    entry.rope_deltas.unwrap_or(0),
                    batch,
                    seq_len,
                    cache_offset,
                )
            } else if cache_offset > 0 {
                Self::compute_position_ids_with_delta(
                    entry.rope_deltas.unwrap_or(0),
                    batch,
                    seq_len,
                    cache_offset,
                )
            } else {
                let pos = mlxcel_core::arange_i32(0, seq_len, 1);
                let pos = mlxcel_core::reshape(&pos, &[1, seq_len]);
                let pos = mlxcel_core::broadcast_to(&pos, &[batch, seq_len]);
                let pos = mlxcel_core::expand_dims(&pos, 0);
                mlxcel_core::broadcast_to(&pos, &[3, batch, seq_len])
            }
        });

        let auto_mask;
        let mask = if mask.is_some() {
            mask
        } else if seq_len > 1 {
            // A single row takes MLX's causal mode instead of the array
            // where MLX fuses it (`prefill_causal_mask`, #3072); the attention
            // layer routes a mask-less multi-token forward through
            // `maskless_prefill_attention`, whose bottom-right alignment
            // matches the `live_len` offset.
            auto_mask = self.layers.first().and_then(|layer| {
                let attn = &layer.attn;
                let attention = mlxcel_core::utils::PrefillAttention::new(
                    attn.num_heads as usize,
                    attn.num_kv_heads as usize,
                    attn.head_dim as usize,
                );
                mlxcel_core::utils::prefill_causal_mask(
                    seq_len,
                    caches[0].live_len(),
                    batch,
                    attention,
                    mlxcel_core::array_dtype(&h),
                )
            });
            auto_mask.as_deref()
        } else {
            // Decode width. The one query row sits at logical position
            // `live_len`, so every key column is permitted: the mask would be
            // uniformly zero, constrain nothing, and only force the masked arm
            // of the fused SDPA. mlx-lm returns None here as well
            // (`create_attention_mask`), and `qwen3_5.rs` carries the same
            // `seq_len > 1` guard (#1686).
            None
        };

        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask, &position_ids);
        }

        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    fn compute_position_ids_with_delta(
        delta: i32,
        batch: i32,
        seq_len: i32,
        cache_offset: i32,
    ) -> UniquePtr<MlxArray> {
        let offset = cache_offset + delta;
        let pos = mlxcel_core::arange_i32(offset, offset + seq_len, 1);
        let pos = mlxcel_core::reshape(&pos, &[1, seq_len]);
        let pos = mlxcel_core::broadcast_to(&pos, &[batch, seq_len]);
        let pos = mlxcel_core::expand_dims(&pos, 0);
        mlxcel_core::broadcast_to(&pos, &[3, batch, seq_len])
    }

    fn can_use_text_only_fast_path(&self, seq_id: SequenceId) -> bool {
        !self.mrope_state.with_entry(Some(seq_id), |entry| {
            entry.position_ids.is_some() || entry.rope_deltas.unwrap_or(0) != 0
        })
    }

    pub(crate) fn forward_batched_decode_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode_with_ids(self, input_ids, seq_ids, batch_caches, |batch_caches| {
            let shape = mlxcel_core::array_shape(input_ids);
            let Some(seq_ids) = seq_ids.filter(|ids| ids.len() == batch_caches.len()) else {
                return crate::multimodal::qwen_vl::forward_batched_with_seq_ids_dispatch(
                    self,
                    input_ids,
                    seq_ids,
                    batch_caches,
                    mask,
                );
            };
            if shape.len() != 2 || shape[1] != 1 {
                return crate::multimodal::qwen_vl::forward_batched_with_seq_ids_dispatch(
                    self,
                    input_ids,
                    Some(seq_ids),
                    batch_caches,
                    mask,
                );
            }
            let offsets = decode_offsets(batch_caches, "PaddleOCR-VL");
            let Some(positions) = self.mrope_state.batched_decode_positions(seq_ids, &offsets)
            else {
                return crate::multimodal::qwen_vl::forward_batched_with_seq_ids_dispatch(
                    self,
                    input_ids,
                    Some(seq_ids),
                    batch_caches,
                    mask,
                );
            };
            let mut plain_rows = Vec::new();
            let mut mrope_rows = Vec::new();
            for (row, &seq_id) in seq_ids.iter().enumerate() {
                if self.can_use_text_only_fast_path(seq_id) {
                    plain_rows.push(row);
                } else {
                    mrope_rows.push(row);
                }
            }
            self.forward_decode_groups(
                input_ids,
                seq_ids,
                batch_caches,
                mask,
                &positions,
                &plain_rows,
                &mrope_rows,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_decode_groups(
        &self,
        input_ids: &MlxArray,
        seq_ids: &[SequenceId],
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: &MlxArray,
        plain_rows: &[usize],
        mrope_rows: &[usize],
    ) -> UniquePtr<MlxArray> {
        let mut outputs: Vec<Option<UniquePtr<MlxArray>>> = std::iter::repeat_with(|| None)
            .take(seq_ids.len())
            .collect();
        for (rows, use_mrope) in [(plain_rows, false), (mrope_rows, true)] {
            if rows.is_empty() {
                continue;
            }
            let ids = take_rows(input_ids, rows, 0);
            let row_mask = mask.map(|value| take_rows(value, rows, 0));
            let logits = if rows.len() == 1 {
                let row = rows[0];
                self.forward_with_sequence_id(
                    &ids,
                    Some(seq_ids[row]),
                    batch_caches[row],
                    row_mask.as_deref(),
                )
            } else {
                let mut caches = select_cache_rows(batch_caches, rows);
                let row_positions = use_mrope.then(|| take_rows(positions, rows, 1));
                self.forward_decode_group(
                    &ids,
                    &mut caches,
                    row_mask.as_deref(),
                    row_positions.as_deref(),
                )
            };
            scatter_group_logits(&mut outputs, rows, &logits);
        }
        concatenate_scattered(outputs, "PaddleOCR-VL")
    }

    fn forward_decode_group(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        let tables = positions.and_then(|positions| {
            self.layers
                .first()
                .map(|layer| layer.attn.mrope.forward(positions))
        });
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "PaddleOCR-VL",
                layer_idx,
            );
            h = if let Some((cos, sin)) = tables.as_ref() {
                let attention = PaddleOcrMropeAttention {
                    attention: &self.layers[layer_idx].attn,
                    cos,
                    sin,
                };
                self.layers[layer_idx].forward_batched(
                    &h,
                    &mut layer_caches,
                    layer_idx,
                    mask,
                    &attention,
                )
            } else {
                self.layers[layer_idx].forward_batched(
                    &h,
                    &mut layer_caches,
                    layer_idx,
                    mask,
                    &self.layers[layer_idx].attn,
                )
            };
        }
        self.lm_head.forward(&self.norm.forward(&h))
    }

    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

impl mlxcel_core::generate::LanguageModel for PaddleOcrTextModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, input_embeddings, caches, mask)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, None, caches, mask, seq_id)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, caches, mask, seq_id)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        Some(self.forward_rows_for_sequence(
            input_ids,
            input_embeddings,
            caches,
            mask,
            seq_id,
            Some(last_pos),
        ))
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_decode_with_ids(input_ids, seq_ids, batch_caches, mask)
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.release_mrope_sequence(seq_id);
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.get_embed_tokens(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        PaddleOcrTextModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
mod mrope_section_tests {
    use super::*;

    /// Regression for issue #650: `apply_mrope` must actually write the H and
    /// W sections (the functional `slice_update` return was dropped, leaving
    /// every dim on the temporal frequencies).
    #[test]
    fn apply_mrope_writes_h_and_w_sections() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let rope = MRoPE::new(12, 10_000.0, vec![2, 2, 2]);
        // freqs [3, batch=1, seq=1, half=6]: axis T = 1.0, H = 2.0, W = 3.0.
        let mut data = Vec::new();
        for axis_val in [1.0f32, 2.0, 3.0] {
            data.extend(std::iter::repeat_n(axis_val, 6));
        }
        let freqs = mlxcel_core::from_slice_f32(&data, &[3, 1, 1, 6]);
        let mixed = rope.apply_mrope(&freqs);
        mlxcel_core::eval(&mixed);
        let expected = [1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0];
        for (i, &want) in expected.iter().enumerate() {
            let v = mlxcel_core::slice(&mixed, &[0, 0, i as i32], &[1, 1, i as i32 + 1]);
            mlxcel_core::eval(&v);
            let got = mlxcel_core::item_f32(&v);
            assert!(
                (got - want).abs() < 1e-6,
                "dim {i}: expected axis value {want}, got {got} (H/W section write dropped?)"
            );
        }
    }
}
