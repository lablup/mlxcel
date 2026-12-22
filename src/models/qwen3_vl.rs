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

//! Qwen3-VL Language Model with Interleaved MRoPE and DeepStack
//!
//! Differs from Qwen2-VL language model:
//! - Interleaved MRoPE (step-3 slicing) instead of chunked sections
//! - q_norm/k_norm (RMSNorm on head_dim) before RoPE
//! - No attention bias (Qwen2-VL has bias)
//! - DeepStack visual feature injection in decoder layers
//!
//! Used by: Qwen3-VL
//! Reference: https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/qwen3_vl/language.py

use crate::models::deepstack_state::DeepStackState;
use crate::models::qwen_mrope_state::{
    MRopeState, concatenate_scattered, decode_offsets, scatter_group_logits, select_cache_rows,
    take_rows,
};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode_with_ids};
use mlxcel_core::layers::{FusedQKVLinear, KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;

// Config.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct Qwen3VLConfig {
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
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub attention_bias: bool, // false for Qwen3-VL
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
}

mlxcel_core::impl_rope_lifting_deserialize!(Qwen3VLConfig);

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
    1e-6
}
fn default_rope_theta() -> f32 {
    1000000.0
}
fn default_group_size() -> i32 {
    64
}
fn default_bits() -> i32 {
    4
}

impl Qwen3VLConfig {
    fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
    fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    /// Give the config the layout of an NVFP4 export's repacked linears
    /// (ModelOpt's triplets, or compressed-tensors' under other names): 4-bit
    /// codes in the 16-element blocks the transcode keeps.
    ///
    /// Such an export has no MLX `quantization` block, and without one
    /// [`Self::group_size`] and [`Self::bits`] are 0, which the quantized
    /// loaders refuse. A config that already has the block is left alone.
    ///
    /// Used by: `load_qwen3_vl` (`src/loading/vlm_qwen.rs`)
    pub(crate) fn declare_modelopt_nvfp4_layout(&mut self) {
        self.quantization.get_or_insert(QuantConfig {
            group_size: crate::models::sanitize::NVFP4_SOURCE_GROUP_SIZE as i32,
            bits: 4,
        });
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
            .unwrap_or_else(|| vec![24, 20, 20])
    }
}

// Interleaved MRoPE.
pub(crate) struct InterleavedMRoPE {
    inv_freq: Vec<f32>,
    mrope_section: Vec<i32>,
    /// Multiplies cos and sin in [`Self::forward`], so the rotated lanes of
    /// Q and K carry it and nothing else does. `1.0` (no multiply) except
    /// for a table built by [`Self::with_inv_freq`].
    attention_factor: f32,
}

impl InterleavedMRoPE {
    pub(crate) fn new(dim: usize, base: f32, mrope_section: Vec<i32>) -> Self {
        let mut inv_freq = Vec::with_capacity(dim / 2);
        for i in (0..dim).step_by(2) {
            inv_freq.push(1.0 / base.powf(i as f32 / dim as f32));
        }
        Self {
            inv_freq,
            mrope_section,
            attention_factor: 1.0,
        }
    }

    /// An MRoPE over explicit inverse frequencies, with an attention factor
    /// that scales cos and sin.
    ///
    /// For a YaRN `rope_parameters` block (Blaizzy/mlx-vlm#2649): `inv_freq`
    /// is the reciprocal of the YaRN divisor table and `attention_factor` the
    /// transformers attention factor, which upstream's
    /// `Qwen3_5RotaryEmbedding` applies to cos and sin the same way.
    /// [`Self::apply_metal`] does not read the factor; its one caller,
    /// Qwen4-Exp, never builds this variant.
    ///
    /// Used by: Qwen 3.5 VLM (`Qwen35Model::set_mrope`)
    pub(crate) fn with_inv_freq(
        inv_freq: Vec<f32>,
        mrope_section: Vec<i32>,
        attention_factor: f32,
    ) -> Self {
        Self {
            inv_freq,
            mrope_section,
            attention_factor,
        }
    }

    /// Build frequencies with MLX's backend arithmetic, matching mlx-vlm's
    /// `1 / base ** (arange(0, dim, 2).astype(float32) / dim)`.
    /// Qwen4-Exp needs these exact frequencies: CPU `powf` differs by a few
    /// ulps, enough to change bf16 rotary outputs and subsequent expert routing.
    pub(crate) fn new_with_backend_frequencies(
        dim: usize,
        base: f32,
        mrope_section: Vec<i32>,
    ) -> Self {
        let steps = mlxcel_core::arange_i32(0, dim as i32, 2);
        let steps = mlxcel_core::astype(&steps, mlxcel_core::dtype::FLOAT32);
        let exponent = mlxcel_core::divide_scalar(&steps, dim as f32);
        let base = mlxcel_core::full_f32(&[], base, mlxcel_core::dtype::FLOAT32);
        let denominator = mlxcel_core::power(&base, &exponent);
        let one = mlxcel_core::full_f32(&[], 1.0, mlxcel_core::dtype::FLOAT32);
        let frequencies = mlxcel_core::divide(&one, &denominator);
        Self {
            inv_freq: mlxcel_core::utils::array_to_vec_f32(&frequencies),
            mrope_section,
            attention_factor: 1.0,
        }
    }

    fn dimension_indices(&self, half_dim: usize) -> Vec<i32> {
        let mut dim_indices: Vec<i32> = vec![0; half_dim]; // default: T
        for (dim_idx, &section_len) in self.mrope_section[1..].iter().enumerate() {
            let src_dim = dim_idx as i32 + 1;
            let offset = dim_idx as i32 + 1;
            let length = section_len * 3;
            let mut idx = offset;
            while idx < length {
                if (idx as usize) < dim_indices.len() {
                    dim_indices[idx as usize] = src_dim;
                }
                idx += 3;
            }
        }

        dim_indices
    }

    /// Qwen4-Exp uses the reference's fused float32 trigonometry and rotation.
    /// Other callers retain the existing precomputed-table path.
    pub(crate) fn apply_metal(
        &self,
        x: &MlxArray,
        positions: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        if !mlxcel_core::metal_is_available() || !mlxcel_core::default_device_is_gpu() {
            return None;
        }
        let half = self.inv_freq.len() as i32;
        let shape = mlxcel_core::array_shape(x);
        if shape.len() != 4
            || half == 0
            || shape[3] < 2 * half
            || mlxcel_core::array_shape(positions) != [3, shape[0], shape[2]]
            || i64::from(shape[0])
                * i64::from(shape[1])
                * i64::from(shape[2])
                * i64::from(shape[3] - half)
                > i64::from(i32::MAX)
        {
            return None;
        }
        let frequencies = mlxcel_core::from_slice_f32(&self.inv_freq, &[half]);
        let selector = mlxcel_core::from_slice_i32(&self.dimension_indices(half as usize), &[half]);
        Some(mlxcel_core::qwen4_mrope_apply(
            x,
            positions,
            &frequencies,
            &selector,
        ))
    }

    /// Compute cos/sin for interleaved MRoPE
    /// position_ids: [3, batch, seq_len] for multimodal, or [batch, seq_len] for text-only
    /// Returns (cos, sin) each [batch, seq_len, head_dim]
    pub(crate) fn forward(
        &self,
        position_ids: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let pos_shape = mlxcel_core::array_shape(position_ids);

        // If 2D, broadcast to [3, batch, seq_len]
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

        // inv_freq: [half_dim] -> [1, 1, half_dim, 1]
        let inv_freq_arr = mlxcel_core::from_slice_f32(&self.inv_freq, &[half_dim]);
        let inv_freq_arr = mlxcel_core::astype(&inv_freq_arr, mlxcel_core::dtype::FLOAT32);
        let inv_freq_4d = mlxcel_core::reshape(&inv_freq_arr, &[1, 1, half_dim, 1]);
        let inv_freq_4d = mlxcel_core::broadcast_to(&inv_freq_4d, &[3, batch, half_dim, 1]);

        // position_ids: [3, batch, seq_len] -> [3, batch, 1, seq_len]
        let pos_expanded = mlxcel_core::reshape(&position_ids_3d, &[3, batch, 1, seq_len]);
        let pos_expanded = mlxcel_core::astype(&pos_expanded, mlxcel_core::dtype::FLOAT32);

        // freqs = inv_freq @ position_ids: [3, batch, half_dim, seq_len]
        let freqs = mlxcel_core::matmul(&inv_freq_4d, &pos_expanded);
        // Transpose: [3, batch, seq_len, half_dim]
        let freqs = mlxcel_core::transpose_axes(&freqs, &[0, 1, 3, 2]);

        // Apply interleaved MRoPE section mixing
        let freqs = self.apply_interleaved_mrope(&freqs);
        // freqs: [batch, seq_len, half_dim]

        // Double the frequencies: [batch, seq_len, head_dim]
        let emb = mlxcel_core::concatenate(&freqs, &freqs, -1);

        let cos = mlxcel_core::cos(&emb);
        let sin = mlxcel_core::sin(&emb);

        if self.attention_factor != 1.0 {
            return (
                mlxcel_core::multiply_scalar(&cos, self.attention_factor),
                mlxcel_core::multiply_scalar(&sin, self.attention_factor),
            );
        }
        (cos, sin)
    }

    /// Apply interleaved MRoPE: reorganize from chunked [TTT...HHH...WWW] to
    /// interleaved [THTHWHTHW...TT]
    /// freqs: [3, batch, seq_len, half_dim]
    /// Returns: [batch, seq_len, half_dim]
    fn apply_interleaved_mrope(&self, freqs: &MlxArray) -> UniquePtr<MlxArray> {
        let freqs_shape = mlxcel_core::array_shape(freqs);
        let _batch = freqs_shape[1];
        let _seq_len = freqs_shape[2];
        let half_dim = freqs_shape[3];

        // Build a per-column source-dimension index: for each position in [0..half_dim],
        // determine which of the 3 MRoPE dimensions (T=0, H=1, W=2) it comes from.
        // Pattern with mrope_section=[s0, s1, s2]:
        //   columns 0..s0*3       use dim 0 (T)
        //   within s0*3..s0*3+s1*3: step-3 starting at offset 1 → dim 1 (H)
        //   within s0*3..s0*3+s2*3: step-3 starting at offset 2 → dim 2 (W)
        // T is the default; H/W overwrite at their interleaved positions.
        let dim_indices = self.dimension_indices(half_dim as usize);

        // Vectorized gather: for each column, take from the appropriate dimension.
        // freqs shape: [3, batch, seq_len, half_dim]
        // We gather along axis 0 using dim_indices broadcast to [1, 1, 1, half_dim].
        let idx_arr = mlxcel_core::from_slice_i32(&dim_indices, &[1, 1, 1, half_dim]);
        let result = mlxcel_core::take_along_axis(freqs, &idx_arr, 0);
        // Squeeze the dimension axis: [1, batch, seq_len, half_dim] → [batch, seq_len, half_dim]
        mlxcel_core::squeeze_axis(&result, 0)
    }
}

/// Apply MRoPE to Q and K tensors
/// q, k: [batch, heads, seq, head_dim]
/// cos, sin: [batch, seq, head_dim]
pub(crate) fn apply_multimodal_rotary_pos_emb(
    q: &MlxArray,
    k: &MlxArray,
    cos: &MlxArray,
    sin: &MlxArray,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    // Expand: [batch, seq, head_dim] -> [batch, 1, seq, head_dim]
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
    // and make every later layer promote its own weight to match. Upstream does
    // the same widen-then-restore: `apply_multimodal_rotary_pos_emb` in
    // https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/rope_utils.py
    // computes at `compute_dtype=mx.float32` and ends with
    // `q_embed.astype(q.dtype)` / `k_embed.astype(k.dtype)` under `cast_output`.
    // Same invariant as lablup/mlxcel#1709: hand back the dtype you were given.
    //
    // This only bites once an image has been seen: the text-only fast path uses
    // plain 1-D `fast_rope`, which preserves dtype and never reaches here.
    let q_embed = mlxcel_core::astype(&q_embed, mlxcel_core::array_dtype(q));
    let k_embed = mlxcel_core::astype(&k_embed, mlxcel_core::array_dtype(k));

    (q_embed, k_embed)
}

pub(crate) fn rotate_half(x: &MlxArray) -> UniquePtr<MlxArray> {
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

// Attention with q_norm/k_norm and Interleaved MRoPE.
struct Attention {
    qkv_proj: FusedQKVLinear,
    o_proj: UnifiedLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    rope_base: f32,
    scale: f32,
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

    fn qk_norm_heads(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (self.q_norm.forward(&q), self.k_norm.forward(&k))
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

struct Qwen3VLMropeAttention<'a> {
    attention: &'a Attention,
    cos: &'a MlxArray,
    sin: &'a MlxArray,
}

impl mlxcel_core::batched_decode::SplitAttention for Qwen3VLMropeAttention<'_> {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttention::split_shape(self.attention)
    }

    fn qk_norm_heads(
        &self,
        q: UniquePtr<MlxArray>,
        k: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        mlxcel_core::batched_decode::SplitAttention::qk_norm_heads(self.attention, q, k)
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
        config: &Qwen3VLConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();
        let head_dim = config.head_dim();
        let num_heads = config.num_attention_heads as i32;
        let num_kv_heads = config.num_kv_heads() as i32;
        let qkv_proj = FusedQKVLinear::from_weights_separate(
            weights,
            &format!("{}.self_attn", prefix),
            gs,
            bits,
            num_heads,
            num_kv_heads,
            head_dim as i32,
        )?;

        let o_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.self_attn.o_proj", prefix),
            gs,
            bits,
        )?;

        let q_norm = load_rms_norm(
            weights,
            &format!("{}.self_attn.q_norm", prefix),
            config.rms_norm_eps,
        )?;
        let k_norm = load_rms_norm(
            weights,
            &format!("{}.self_attn.k_norm", prefix),
            config.rms_norm_eps,
        )?;

        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim: head_dim as i32,
            rope_base: config.rope_theta,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    /// `cos`/`sin` are the interleaved MRoPE tables the model builds once per
    /// forward (`Qwen3VLModel::mrope`), shared by every layer.
    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        cos: &MlxArray,
        sin: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let (q, k, v) = self.qkv_proj.forward(x);

        // Reshape: [B, L, dim] -> [B, L, heads, head_dim]
        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Apply q_norm/k_norm BEFORE RoPE and transpose
        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        // Transpose: [B, L, heads, head_dim] -> [B, heads, L, head_dim]
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        // Apply interleaved MRoPE
        let (q, k) = apply_multimodal_rotary_pos_emb(&q, &k, cos, sin);

        // KV cache
        let (k, v) = cache.update_and_fetch(k, v);

        // K and V stay GQA-shaped: the fused SDPA below broadcasts KV heads
        // internally, so expanding them here only writes an n_rep-sized copy of
        // the whole live cache on every decode step. `qwen3.rs` hands the cache
        // output straight to attention the same way.

        // Attention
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
            // #3051).
            mlxcel_core::causal_attention(&q, &k, &v, self.scale, 0.0, 0)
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

        // [B, heads, L, head_dim] -> [B, L, dim]
        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        self.o_proj.forward(&output)
    }

    fn forward_text_only(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let (q, k, v) = self.qkv_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = self.q_norm.forward(&q);
        let k = self.k_norm.forward(&k);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);

        let (k, v) = cache.update_and_fetch(k, v);

        // K and V stay GQA-shaped: the fused SDPA below broadcasts KV heads
        // internally, so expanding them here only writes an n_rep-sized copy of
        // the whole live cache on every decode step. `qwen3.rs` hands the cache
        // output straight to attention the same way.

        let output = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &k, &v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(&q, &k, &v, self.scale, mask_ptr, 0.0, 0)
            }
        };

        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[b, l, -1]);
        self.o_proj.forward(&output)
    }
}

// MLP (SwiGLU, same as Qwen2-VL/Llama).
struct MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl MLP {
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();
        Ok(Self {
            gate_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.mlp.gate_proj", prefix),
                gs,
                bits,
            )?,
            up_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.mlp.up_proj", prefix),
                gs,
                bits,
            )?,
            down_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{}.mlp.down_proj", prefix),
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

// Decoder Layer.
struct DecoderLayer {
    attn: Attention,
    mlp: MLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl DecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        config: &Qwen3VLConfig,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            attn: Attention::from_weights(weights, config, prefix)?,
            mlp: MLP::from_weights(weights, config, prefix)?,
            input_layernorm: load_rms_norm(
                weights,
                &format!("{}.input_layernorm", prefix),
                config.rms_norm_eps,
            )?,
            post_attention_layernorm: load_rms_norm(
                weights,
                &format!("{}.post_attention_layernorm", prefix),
                config.rms_norm_eps,
            )?,
        })
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        cos: &MlxArray,
        sin: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let r = self
            .attn
            .forward(&self.input_layernorm.forward(x), cache, mask, cos, sin);
        let h = mlxcel_core::add(x, &r);
        let r = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &r)
    }

    fn forward_text_only(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let r = self
            .attn
            .forward_text_only(&self.input_layernorm.forward(x), cache, mask);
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
        let (q, k, v) = self.attn.qkv_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches, seq_len, 0, "Qwen3VL", layer_idx,
        );
        let attention_output = mlxcel_core::batched_decode::forward_split_attention(
            attention, &q, &k, &v, caches, &metadata, mask,
        );
        let attention_output = self.attn.o_proj.forward(&attention_output);
        let h = mlxcel_core::add(x, &attention_output);
        let r = self.mlp.forward(&self.post_attention_layernorm.forward(&h));
        mlxcel_core::add(&h, &r)
    }
}

fn load_rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    let key = format!("{}.weight", prefix);
    let weight = weights
        .get(&key)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", key))?;
    Ok(RMSNorm::new(weight, eps))
}

// Qwen3VLModel - Full language model with DeepStack support.
pub struct Qwen3VLModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<DecoderLayer>,
    norm: RMSNorm,
    lm_head: UnifiedLinear,
    /// Interleaved MRoPE shared by every layer. The tables depend only on the
    /// position ids, so the model builds them once per forward and threads
    /// `(cos, sin)` into each layer (#1686), as `qwen2_vl.rs` and mlx-vlm do.
    mrope: InterleavedMRoPE,
    _config: Qwen3VLConfig,
    /// Per-sequence MRoPE state (mlx-vlm PR #1095). Each row
    /// in a server batch needs its own delta — the legacy fallback slot
    /// preserves CLI/single-row behavior when no `SequenceId` is plumbed.
    mrope_state: MRopeState,
    /// Per-sequence DeepStack state (visual position masks and per-layer
    /// visual embeddings), bound alongside the MRoPE entry (#2567).
    deepstack_state: DeepStackState,
}

/// Diagnostics-only result from the eager Qwen3-VL language path.
///
/// The snapshots are taken immediately after each configured DeepStack
/// residual injection. Normal generation never constructs this value.
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub struct Qwen3VLDeepStackDiagnostics {
    pub logits: UniquePtr<MlxArray>,
    pub post_injection_hidden_states: Vec<UniquePtr<MlxArray>>,
}

impl Qwen3VLModel {
    /// Head counts and head dim for [`mlxcel_core::utils::prefill_causal_mask`]
    /// (#3051).
    fn prefill_attention(&self) -> mlxcel_core::utils::PrefillAttention {
        mlxcel_core::utils::PrefillAttention::new(
            self._config.num_attention_heads,
            self._config.num_kv_heads(),
            self._config.head_dim(),
        )
    }

    pub fn from_weights(weights: &WeightMap, config: &Qwen3VLConfig) -> Result<Self, String> {
        let gs = config.group_size();
        let bits = config.bits();

        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", gs, bits)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(DecoderLayer::from_weights(
                weights,
                config,
                &format!("model.layers.{}", i),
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
            mrope: InterleavedMRoPE::new(
                config.head_dim(),
                config.rope_theta,
                config.mrope_section(),
            ),
            _config: config.clone(),
            mrope_state: MRopeState::new(),
            deepstack_state: DeepStackState::new(),
        })
    }

    /// Set MRoPE state for the legacy/non-server caller. Used by the CLI
    /// generate path and by the vision wrapper when a `SequenceId` is not
    /// (yet) available.
    pub fn set_mrope_state(&self, position_ids: UniquePtr<MlxArray>, rope_deltas: i32) {
        self.mrope_state.set_fallback(position_ids, rope_deltas);
    }

    /// Set MRoPE state for a specific server-side sequence so the cached
    /// per-sequence delta no longer leaks across requests.
    pub fn set_mrope_state_for_sequence(
        &self,
        seq_id: SequenceId,
        position_ids: UniquePtr<MlxArray>,
        rope_deltas: i32,
    ) {
        self.mrope_state
            .set_for_sequence(seq_id, position_ids, rope_deltas);
    }

    /// Clear the legacy/fallback MRoPE state (for new image/video).
    pub fn clear_mrope_state(&self) {
        self.mrope_state.clear_fallback();
    }

    /// Drop a server sequence's MRoPE and DeepStack entries so the
    /// per-sequence maps do not grow without bound across requests.
    pub fn release_mrope_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.release_sequence(seq_id);
        self.deepstack_state.release_sequence(seq_id);
    }

    /// Move whatever the fallback slots hold (MRoPE and DeepStack) into the
    /// per-sequence maps under `seq_id`. Called by the scheduler right after
    /// the vision wrapper's `get_input_embeddings` has populated the fallback
    /// slots, so this sequence's prefill injects its own DeepStack features
    /// and its decode steps resolve the MRoPE state by id instead of by leaky
    /// scalar (#2567).
    pub fn bind_mrope_state_to_sequence(&self, seq_id: SequenceId) {
        self.mrope_state.bind_fallback_to_sequence(seq_id);
        self.deepstack_state.bind_fallback_to_sequence(seq_id);
    }

    /// Remove and return the per-sequence MRoPE entry under `seq_id`
    /// without dropping the contained position-id tensor. Used by the
    /// server preemption path so the entry can survive an evict-and-
    /// reallocate cycle (follow-up).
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

    /// Set DeepStack state after vision processing (fallback slot; the
    /// scheduler binds it to the request's sequence right afterwards).
    pub fn set_deepstack_state(
        &self,
        visual_pos_masks: UniquePtr<MlxArray>,
        deepstack_visual_embeds: Vec<UniquePtr<MlxArray>>,
    ) {
        self.deepstack_state
            .set_fallback(visual_pos_masks, deepstack_visual_embeds);
    }

    /// Clear the fallback DeepStack state. Per-sequence entries are released
    /// with their sequences.
    pub fn clear_deepstack_state(&self) {
        self.deepstack_state.clear_fallback();
    }

    /// Remove and return `seq_id`'s DeepStack entry (scheduler preemption).
    pub(crate) fn take_deepstack_entry(
        &self,
        seq_id: SequenceId,
    ) -> Option<crate::models::deepstack_state::DeepStackEntry> {
        self.deepstack_state.take_for_sequence(seq_id)
    }

    /// Re-install a taken DeepStack entry under a (possibly new) `seq_id`.
    pub(crate) fn install_deepstack_entry(
        &self,
        seq_id: SequenceId,
        entry: crate::models::deepstack_state::DeepStackEntry,
    ) {
        self.deepstack_state.bind_for_sequence(seq_id, entry);
    }

    /// Whether the row resolved by `seq_id` needs neither MRoPE positions nor
    /// a DeepStack injection, so plain 1-D RoPE decode is exact for it. Both
    /// checks read the row's own entry (#2567).
    fn can_use_text_only_fast_path(&self, seq_id: Option<SequenceId>) -> bool {
        let has_mrope_state = self.mrope_state.with_entry(seq_id, |entry| {
            entry.position_ids.is_some() || entry.rope_deltas.unwrap_or(0) != 0
        });
        !has_mrope_state && !self.deepstack_state.has_entry(seq_id)
    }

    /// DeepStack: add visual features at image positions in hidden states
    ///
    /// Used by: Qwen3-VL, Qwen3-VL MoE (through their own text models) and
    /// [`crate::models::cohere_compass::CohereCompassTextModel`], which reuses
    /// the identical Qwen3-VL DeepStack injection behind a Command-style
    /// decoder.
    pub(crate) fn deepstack_process(
        h: &MlxArray,
        visual_pos_masks: &MlxArray,
        visual_embeds: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        // visual_pos_masks: [batch, seq_len] bool mask of image positions
        // visual_embeds: [total_image_tokens, hidden_size]
        // h: [batch, seq_len, hidden_size]
        let h_shape = mlxcel_core::array_shape(h);
        let batch = h_shape[0];

        if batch == 1 {
            // Fast path for batch_size=1
            let mask_1d = mlxcel_core::slice(visual_pos_masks, &[0, 0], &[1, h_shape[1]]);
            let mask_1d = mlxcel_core::squeeze_axis(&mask_1d, 0);

            // Find image positions from mask
            mlxcel_core::eval(&mask_1d);
            let mask_shape = mlxcel_core::array_shape(&mask_1d);
            let seq_len = mask_shape[0] as usize;

            // Read mask values - convert to i32 first for reliable reading of bool arrays
            let mask_i32 = mlxcel_core::astype(&mask_1d, mlxcel_core::dtype::INT32);
            mlxcel_core::eval(&mask_i32);

            let mut image_positions = Vec::new();
            for i in 0..seq_len {
                let val = mlxcel_core::slice(&mask_i32, &[i as i32], &[i as i32 + 1]);
                mlxcel_core::eval(&val);
                if mlxcel_core::item_i32(&val) != 0 {
                    image_positions.push(i as i32);
                }
            }

            if image_positions.is_empty() {
                return mlxcel_core::copy(h);
            }

            // Extract the batch slice: [seq_len, hidden_size]
            let batch_h = mlxcel_core::slice(h, &[0, 0, 0], &[1, h_shape[1], h_shape[2]]);
            let batch_h = mlxcel_core::squeeze_axis(&batch_h, 0);

            // Create index array for image positions
            let idx_arr =
                mlxcel_core::from_slice_i32(&image_positions, &[image_positions.len() as i32]);

            // Add visual_embeds at image positions
            // h[image_positions] += visual_embeds
            let current_vals = mlxcel_core::take(&batch_h, &idx_arr, 0);
            let n_img = image_positions.len() as i32;
            let visual_slice = mlxcel_core::slice(visual_embeds, &[0, 0], &[n_img, h_shape[2]]);
            let updated_vals = mlxcel_core::add(&current_vals, &visual_slice);

            // Build result by scatter
            // For simplicity, use the full tensor approach:
            // result = h.copy(), then update positions
            // `slice_update` is functional (returns a new array); the result
            // MUST be captured or the write is lost (issue #650, same class as
            // the Granite 4 Vision blindness fixed by `inject_at_positions`).
            // Contiguous image runs (the single-image case) collapse to one
            // slice_update; disjoint runs fall back to per-row.
            let mut result = mlxcel_core::copy(&batch_h);
            let contiguous = image_positions
                .iter()
                .enumerate()
                .all(|(i, &p)| p == image_positions[0] + i as i32);
            if contiguous {
                let start = image_positions[0];
                result = mlxcel_core::slice_update(
                    &result,
                    &updated_vals,
                    &[start, 0],
                    &[start + n_img, h_shape[2]],
                );
            } else {
                for (local_idx, &pos) in image_positions.iter().enumerate() {
                    let val = mlxcel_core::slice(
                        &updated_vals,
                        &[local_idx as i32, 0],
                        &[local_idx as i32 + 1, h_shape[2]],
                    );
                    result =
                        mlxcel_core::slice_update(&result, &val, &[pos, 0], &[pos + 1, h_shape[2]]);
                }
            }

            mlxcel_core::expand_dims(&result, 0)
        } else {
            // General batch path (unlikely for inference but handle it)
            mlxcel_core::copy(h)
        }
    }

    /// Forward pass with DeepStack support
    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_for_sequence(input_ids, input_embeddings, caches, mask, None)
    }

    /// Run the eager production layer loop and expose the states immediately
    /// after each DeepStack injection.
    ///
    /// This entry is compiled only for the actual-checkpoint XLA oracle. It
    /// shares every operation with [`Self::forward_for_sequence`] and merely
    /// copies the selected post-hook tensors before final norm and LM head.
    #[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
    pub fn forward_deepstack_diagnostics(
        &self,
        input_ids: &MlxArray,
        input_embeddings: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> Qwen3VLDeepStackDiagnostics {
        let (hidden, post_injection_hidden_states) = self
            .forward_hidden_for_sequence_inner::<true, true>(
                input_ids,
                Some(input_embeddings),
                caches,
                mask,
                None,
            );
        let logits = self.lm_head.forward(&hidden);
        Qwen3VLDeepStackDiagnostics {
            logits,
            post_injection_hidden_states,
        }
    }

    /// Internal forward path that takes an optional `SequenceId` so the
    /// cached MRoPE state is resolved per row.
    pub(crate) fn forward_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden_for_sequence(input_ids, input_embeddings, caches, mask, seq_id);
        self.lm_head.forward(&h)
    }

    /// [`Self::forward_for_sequence`] projecting only position `last_pos`
    /// through the LM head: `[B, 1, vocab]`, the row a prefill samples
    /// (#3070). MRoPE resolution and DeepStack injection run over every
    /// position exactly as in the full forward, and the final norm acts per
    /// position, so the row equals the full forward's.
    ///
    /// Used by: `LanguageModel::last_row_logits` of `Qwen3VLModel` and of the
    /// Qwen3-VL wrapper.
    pub(crate) fn last_logits_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_hidden_for_sequence(input_ids, input_embeddings, caches, mask, seq_id);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.lm_head.forward(&row)
    }

    /// Apply the language-model head to `[B, L, hidden_size]` hidden states.
    ///
    /// Used by: the Qwen3-VL reranker (#1356), which needs the yes/no logits at
    /// a single position and would otherwise have to materialize the whole
    /// `[B, L, vocab_size]` tensor through [`Self::forward_for_sequence`] just
    /// to slice one row out of it.
    pub(crate) fn lm_head_forward(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.lm_head.forward(hidden)
    }

    /// Run the decoder and the final norm, returning the `[B, L, hidden_size]`
    /// hidden states without applying `lm_head`.
    ///
    /// Used by: Qwen3VL generation (through [`Self::forward_for_sequence`]),
    /// Qwen3VLEmbedding, #1356 (Qwen3-VL reranker), MageFlow (image
    /// conditioner).
    pub(crate) fn forward_hidden(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_for_sequence(input_ids, input_embeddings, caches, mask, None)
    }

    /// [`Self::forward_hidden`] without the final norm: the last decoder
    /// layer's `[B, L, hidden_size]` output (after DeepStack injection),
    /// upstream mlx-vlm's `apply_final_norm=False`. The MRoPE and DeepStack
    /// handling is the same code path, so the normed output of this function
    /// equals [`Self::forward_hidden`] bit for bit.
    ///
    /// Used by: QwenImage (the Qwen-Image-2.1 prompt conditioner).
    pub(crate) fn forward_hidden_pre_norm(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_for_sequence_inner::<false, false>(
            input_ids,
            input_embeddings,
            caches,
            mask,
            None,
        )
        .0
    }

    /// Head-free body of [`Self::forward_for_sequence`]: MRoPE position
    /// handling, DeepStack injection and the final norm, with no `lm_head`.
    fn forward_hidden_for_sequence(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> UniquePtr<MlxArray> {
        self.forward_hidden_for_sequence_inner::<false, true>(
            input_ids,
            input_embeddings,
            caches,
            mask,
            seq_id,
        )
        .0
    }

    /// `FINAL_NORM` false returns the last layer's output without the final
    /// norm ([`Self::forward_hidden_pre_norm`]); every other caller passes true.
    fn forward_hidden_for_sequence_inner<const CAPTURE_DEEPSTACK: bool, const FINAL_NORM: bool>(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
    ) -> (UniquePtr<MlxArray>, Vec<UniquePtr<MlxArray>>) {
        let cache_offset = caches[0].offset;
        if input_embeddings.is_none() && cache_offset == 0 {
            self.clear_mrope_state();
            // Only the fallback slot is cleared: a bound server row reads its
            // own entry, so another request's DeepStack state stays put
            // (#2567). On the server the fallback is already drained at
            // admission; on the CLI, whose raw-completion client forwards
            // under an unbound id, a fresh text-only prompt ends the previous
            // image request as before.
            self.clear_deepstack_state();
        }

        if input_embeddings.is_none() && self.can_use_text_only_fast_path(seq_id) {
            return (
                self.forward_text_only_hidden::<FINAL_NORM>(input_ids, caches, mask),
                Vec::new(),
            );
        }

        let mut h = if let Some(embeds) = input_embeddings {
            mlxcel_core::copy(embeds)
        } else {
            self.embed_tokens.forward(input_ids)
        };

        let ids_shape = mlxcel_core::array_shape(input_ids);
        let batch = ids_shape[0];
        let seq_len = ids_shape[1];

        // Compute position_ids using this sequence's MRoPE entry.
        let position_ids = self.mrope_state.with_entry(seq_id, |entry| {
            if let Some(ref stored_pos) = entry.position_ids {
                // Sufficiency check: reuse cached entry when it covers the needed range,
                // including during chunked prefill where cache_offset > 0.
                // This matches upstream mlx-vlm PR #1048 (commit 1bf7742) which relaxed
                // the equality guard to shape[-1] >= cache_offset + seq_length.
                //
                // (upstream mlx-vlm PR #1040, commit 58e2435): also validate
                // pos_shape[1] == batch so sequential requests with different batch_sizes
                // do not reuse stale position IDs and crash on broadcast_shapes.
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

        // Create causal mask if needed. Size it from the cache's live window
        // (`live_len() = offset - live_start`), not the monotonic
        // `cache_offset`. Under `--max-kv-size`, `trim_front` advances
        // `live_start` while `offset` keeps growing; `update_and_fetch` then
        // returns only `live_len` keys, so an `offset`-sized mask would be
        // wider than the live K/V and trip `broadcast_shapes`. With no trim
        // (`live_start == 0`), `live_len == cache_offset`, so this is
        // byte-identical to the untrimmed path. `cache_offset` stays monotonic
        // above because position_ids/RoPE need absolute positions. See issue
        // #421 (mirrors #419/#420).
        // A single-row prefill takes MLX's causal mode instead of the array
        // (`prefill_causal_mask`, #3051); the attention layer routes a
        // mask-less multi-token forward through `causal_attention`, whose
        // bottom-right alignment matches the `live_len` offset below.
        let auto_mask;
        let mask = if mask.is_some() {
            mask
        } else if seq_len > 1 {
            auto_mask = mlxcel_core::utils::prefill_causal_mask(
                seq_len,
                caches[0].live_len(),
                batch,
                self.prefill_attention(),
                mlxcel_core::array_dtype(&h),
            );
            auto_mask.as_deref()
        } else {
            // Decode width. The one query row sits at logical position
            // `live_len`, so every key column is permitted: the mask would be
            // uniformly zero, constrain nothing, and only force the masked arm
            // of the fused SDPA. mlx-lm returns None here as well
            // (`create_attention_mask`), and `qwen3_5.rs` carries the same
            // `seq_len > 1` guard. The sizing note above still governs prefill.
            None
        };

        // MRoPE tables, built once per forward from this sequence's
        // `position_ids` rather than once per layer. Every layer's rope config
        // is identical, so the per-layer builds this replaces recomputed the
        // same arrays `num_hidden_layers` times per decoded token (#1686).
        let (cos, sin) = self.mrope.forward(&position_ids);

        // This sequence's DeepStack entry (the fallback for the CLI).
        self.deepstack_state.with_entry(seq_id, |deepstack| {
            let mut post_injection_hidden_states = Vec::new();

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                h = layer.forward(&h, &mut caches[layer_idx], mask, &cos, &sin);

                // DeepStack: inject visual features after this layer
                if let Some(entry) = deepstack
                    && layer_idx < entry.embeds.len()
                    && cache_offset == 0
                {
                    h = Self::deepstack_process(
                        &h,
                        &entry.visual_pos_masks,
                        &entry.embeds[layer_idx],
                    );
                    if CAPTURE_DEEPSTACK {
                        post_injection_hidden_states.push(mlxcel_core::copy(
                            h.as_ref().expect("DeepStack hidden state"),
                        ));
                    }
                }
            }

            if FINAL_NORM {
                (self.norm.forward(&h), post_injection_hidden_states)
            } else {
                (h, post_injection_hidden_states)
            }
        })
    }

    /// Head-free text-only fast path: no MRoPE state, no DeepStack, plain 1-D
    /// RoPE. For a sequence with no vision tokens the three MRoPE sections all
    /// carry the same position, so this is numerically the multimodal path.
    fn forward_text_only_hidden<const FINAL_NORM: bool>(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward_text_only(&h, &mut caches[layer_idx], mask);
        }

        if FINAL_NORM { self.norm.forward(&h) } else { h }
    }

    /// Compute `[3, batch, seq_len]` position ids by adding `delta` to a
    /// sequential range starting at `cache_offset`.
    ///
    /// Used by: Qwen3-VL and
    /// [`crate::models::cohere_compass::CohereCompassTextModel`], which shares
    /// the Qwen-VL MRoPE decode rule (every new token advances all three axes
    /// by one from `cache_offset + rope_delta`).
    pub(crate) fn compute_position_ids_with_delta(
        delta: i32,
        batch: i32,
        seq_len: i32,
        cache_offset: i32,
    ) -> UniquePtr<MlxArray> {
        let offset = cache_offset + delta;

        // Fast path for single-token decode (seq_len=1, batch=1):
        // avoid arange+reshape+broadcast chain; directly construct [3, 1, 1].
        if seq_len == 1 && batch == 1 {
            return mlxcel_core::from_slice_i32(&[offset, offset, offset], &[3, 1, 1]);
        }

        let pos = mlxcel_core::arange_i32(offset, offset + seq_len, 1);
        let pos = mlxcel_core::reshape(&pos, &[1, seq_len]);
        let pos = mlxcel_core::broadcast_to(&pos, &[batch, seq_len]);
        let pos = mlxcel_core::expand_dims(&pos, 0);
        mlxcel_core::broadcast_to(&pos, &[3, batch, seq_len])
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

    /// Native sequence-aware decode. Each row's DeepStack entry is keyed by
    /// its sequence (#2567); a row that owns one leaves the plain group through
    /// `can_use_text_only_fast_path`, and decode never injects (offset 0 only).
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

            let offsets = decode_offsets(batch_caches, "Qwen3VL");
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
                if self.can_use_text_only_fast_path(Some(seq_id)) {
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
            let logits = if rows.len() == 1 {
                let row = rows[0];
                let ids = take_rows(input_ids, rows, 0);
                let row_mask = mask.map(|value| take_rows(value, rows, 0));
                self.forward_with_sequence_id(
                    &ids,
                    Some(seq_ids[row]),
                    batch_caches[row],
                    row_mask.as_deref(),
                )
            } else {
                let ids = take_rows(input_ids, rows, 0);
                let row_mask = mask.map(|value| take_rows(value, rows, 0));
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
        concatenate_scattered(outputs, "Qwen3VL")
    }

    fn forward_decode_group(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        let tables = positions.map(|positions| self.mrope.forward(positions));
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "Qwen3VL",
                layer_idx,
            );
            h = if let Some((cos, sin)) = tables.as_ref() {
                let attention = Qwen3VLMropeAttention {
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
}

// LanguageModel trait implementation.
impl mlxcel_core::generate::LanguageModel for Qwen3VLModel {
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
        Some(self.last_logits_for_sequence(
            input_ids,
            input_embeddings,
            caches,
            mask,
            seq_id,
            last_pos,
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
        Qwen3VLModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("qwen3_vl")
    }
}

#[cfg(test)]
#[path = "qwen3_vl_tests.rs"]
pub(crate) mod qwen3_vl_tests;

#[cfg(test)]
mod deepstack_injection_tests {
    use super::*;

    /// Regression for issue #650: `deepstack_process` must add the visual
    /// embeds at image positions (the functional `slice_update` return was
    /// dropped, silently skipping the whole injection).
    #[test]
    fn deepstack_process_adds_visual_embeds_at_image_positions() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let hidden = 4i32;
        let seq = 5i32;
        let h = mlxcel_core::full_f32(&[1, seq, hidden], 1.0, mlxcel_core::dtype::FLOAT32);
        // Image positions 1..=3 (contiguous run).
        let mask_vals = [0.0f32, 1.0, 1.0, 1.0, 0.0];
        let mask = mlxcel_core::from_slice_f32(&mask_vals, &[1, seq]);
        let mask = mlxcel_core::astype(&mask, mlxcel_core::dtype::BOOL);
        let visual = mlxcel_core::full_f32(&[3, hidden], 10.0, mlxcel_core::dtype::FLOAT32);

        let out = Qwen3VLModel::deepstack_process(&h, &mask, &visual);
        mlxcel_core::eval(&out);

        for pos in 0..seq {
            let v = mlxcel_core::slice(&out, &[0, pos, 0], &[1, pos + 1, 1]);
            mlxcel_core::eval(&v);
            let got = mlxcel_core::item_f32(&v);
            let want = if (1..=3).contains(&pos) { 11.0 } else { 1.0 };
            assert!(
                (got - want).abs() < 1e-6,
                "pos {pos}: expected {want}, got {got} (injection dropped?)"
            );
        }
    }
}
