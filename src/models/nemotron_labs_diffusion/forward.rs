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

//! The block forwards of Nemotron-Labs-Diffusion's model-owned decode loops.
//!
//! One decoder stack, three ways to read the KV cache ([`BlockCaches`]) and
//! two attention paths ([`NldAttention`]):
//!
//! - `Append` writes the block's K/V and attends causally: prompt prefill,
//!   a block commit, and the self-speculative verify forward.
//! - `ReadOnly` attends bidirectionally over the frozen prefix plus the
//!   block and writes nothing: a denoising step and the self-speculative
//!   draft.
//! - `ReadOnlyCausal` reads the same keys causally and writes nothing: the
//!   extra forward `ar_weight > 0` mixes into a denoising step.
//!
//! `Eager` is the reference's `transformers_parity` attention, which its
//! `native` sampler switches on for the whole `generate_blocks` call. `Fast`
//! is MLX's scaled-dot-product attention, as every other sampler and
//! `linear_spec_generate` use: no mask for a bidirectional forward and MLX's
//! causal mode (bottom-right aligned over prefix plus block) for a causal
//! one, the calls Ministral 3's own attention makes. The reference's `bm32`
//! MLP kernel, the other half of its parity switch, exists only on Metal.

use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::NemotronLabsDiffusionModel;
use super::lora::NldDraftLora;
use crate::models::ministral3::{TransformerBlock, get_llama4_attn_scale};

/// The attention a block forward runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NldAttention {
    /// mlx-vlm `_transformers_eager_attention`: f32 scores and softmax.
    Eager,
    /// MLX scaled-dot-product attention in the activation dtype.
    Fast,
}

/// The caches one block forward reads, and whether it writes them.
pub(super) enum BlockCaches<'a> {
    Append(&'a mut [KVCache]),
    ReadOnly(&'a [KVCache]),
    ReadOnlyCausal(&'a [KVCache]),
}

impl BlockCaches<'_> {
    fn offset(&self) -> i32 {
        match self {
            BlockCaches::Append(caches) => caches.first().map_or(0, |c| c.offset),
            BlockCaches::ReadOnly(caches) | BlockCaches::ReadOnlyCausal(caches) => {
                caches.first().map_or(0, |c| c.offset)
            }
        }
    }

    fn causal(&self) -> bool {
        !matches!(self, BlockCaches::ReadOnly(_))
    }
}

impl NemotronLabsDiffusionModel {
    /// Final-normed hidden states `[1, L, hidden]` for `ids` at the cache
    /// offset, appending the block K/V to `caches` and attending causally
    /// (prompt prefill, block commit, self-speculative verify).
    pub(crate) fn hidden_append(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        attention: NldAttention,
    ) -> UniquePtr<MlxArray> {
        self.hidden(ids, BlockCaches::Append(caches), attention, None)
    }

    /// Final-normed hidden states `[1, L, hidden]` for `ids` attending
    /// bidirectionally over the frozen cache prefix plus `ids`, without
    /// writing the cache (one denoising step).
    pub(crate) fn hidden_readonly(
        &self,
        ids: &MlxArray,
        caches: &[KVCache],
        attention: NldAttention,
    ) -> UniquePtr<MlxArray> {
        self.hidden(ids, BlockCaches::ReadOnly(caches), attention, None)
    }

    /// [`Self::hidden_readonly`] with a causal mask over the block: row `i`
    /// sees the prefix and the block up to `i`. The cache is not written.
    pub(crate) fn hidden_readonly_causal(
        &self,
        ids: &MlxArray,
        caches: &[KVCache],
        attention: NldAttention,
    ) -> UniquePtr<MlxArray> {
        self.hidden(ids, BlockCaches::ReadOnlyCausal(caches), attention, None)
    }

    /// The self-speculative draft forward: [`Self::hidden_readonly`] with
    /// [`NldAttention::Fast`] and the draft LoRA added to every `o_proj`.
    pub(crate) fn hidden_draft(
        &self,
        ids: &MlxArray,
        caches: &[KVCache],
        lora: &NldDraftLora,
    ) -> UniquePtr<MlxArray> {
        self.hidden(
            ids,
            BlockCaches::ReadOnly(caches),
            NldAttention::Fast,
            Some(lora),
        )
    }

    fn hidden(
        &self,
        ids: &MlxArray,
        mut caches: BlockCaches<'_>,
        attention: NldAttention,
        lora: Option<&NldDraftLora>,
    ) -> UniquePtr<MlxArray> {
        let model = self.decoder();
        let offset = caches.offset();
        let mut h = model.embed_tokens.forward(ids);
        let seq_len = mlxcel_core::array_shape(&h)[1];
        let attn_scale = match &model.rope_params {
            Some(params) => get_llama4_attn_scale(
                seq_len,
                offset,
                params.llama_4_scaling_beta,
                params.original_max_position_embeddings,
            ),
            None => vec![1.0; seq_len as usize],
        };
        for (index, layer) in model.layers.iter().enumerate() {
            let pass = LayerPass {
                attn_scale: &attn_scale,
                offset,
                index,
                attention,
                lora,
            };
            h = layer_forward(layer, &h, &mut caches, &pass);
        }
        model.norm.forward(&h)
    }
}

/// What one layer of a block forward needs besides its input and caches.
struct LayerPass<'a> {
    attn_scale: &'a [f32],
    offset: i32,
    index: usize,
    attention: NldAttention,
    lora: Option<&'a NldDraftLora>,
}

/// One decoder layer of a block forward.
fn layer_forward(
    layer: &TransformerBlock,
    x: &MlxArray,
    caches: &mut BlockCaches<'_>,
    pass: &LayerPass<'_>,
) -> UniquePtr<MlxArray> {
    let attn = &layer.self_attn;
    let (offset, index) = (pass.offset, pass.index);
    let normed = layer.input_layernorm.forward(x);
    let shape = mlxcel_core::array_shape(&normed);
    let (b, l) = (shape[0], shape[1]);

    let q = attn.q_proj.forward(&normed);
    let k = attn.k_proj.forward(&normed);
    let v = attn.v_proj.forward(&normed);
    let q = mlxcel_core::reshape(&q, &[b, l, attn.num_heads, attn.head_dim]);
    let k = mlxcel_core::reshape(&k, &[b, l, attn.num_kv_heads, attn.head_dim]);
    let v = mlxcel_core::reshape(&v, &[b, l, attn.num_kv_heads, attn.head_dim]);
    let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
    let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
    let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);
    let q = attn.rotate(&q, offset);
    let k = attn.rotate(&k, offset);

    // Llama 4 per-position scale, cast to the query dtype as Ministral 3 does.
    let scale_arr = mlxcel_core::from_slice_f32(pass.attn_scale, &[1, 1, l, 1]);
    let scale_arr = mlxcel_core::astype(&scale_arr, mlxcel_core::array_dtype(&q));
    let q = mlxcel_core::multiply(&q, &scale_arr);

    let causal = caches.causal() && l > 1;
    let (keys, values) = match caches {
        BlockCaches::Append(c) => c[index].update_and_fetch(k, v),
        BlockCaches::ReadOnly(c) | BlockCaches::ReadOnlyCausal(c) => {
            match c[index].visible_state() {
                Some((pk, pv)) => (
                    mlxcel_core::concatenate(&pk, &k, 2),
                    mlxcel_core::concatenate(&pv, &v, 2),
                ),
                // A dense cache always exposes its prefix; one that does not
                // must be empty, or the block would silently drop the prefix.
                None => {
                    assert_eq!(
                        offset, 0,
                        "read-only block forward over a cache that hides its {offset}-token prefix"
                    );
                    (k, v)
                }
            }
        }
    };

    let out = match pass.attention {
        NldAttention::Eager => eager_attention(&q, &keys, &values, attn.scale, causal),
        NldAttention::Fast => fast_attention(&q, &keys, &values, attn.scale, causal),
    };
    let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
    let out = mlxcel_core::reshape(&out, &[b, l, attn.num_heads * attn.head_dim]);
    let projected = attn.o_proj.forward(&out);
    let projected = match pass.lora {
        Some(lora) => lora.apply(index, &out, &projected),
        None => projected,
    };
    let h = mlxcel_core::add(x, &projected);
    let normed = layer.post_attention_layernorm.forward(&h);
    mlxcel_core::add(&h, &layer.mlp.forward(&normed))
}

/// MLX scaled-dot-product attention for `q` `[B, H, L, D]` against `keys` /
/// `values` `[B, KVH, S, D]`: MLX's causal mode (key `j` hidden from query
/// `i` when `j > i + (S - L)`) or no mask.
fn fast_attention(
    q: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    causal: bool,
) -> UniquePtr<MlxArray> {
    if causal {
        mlxcel_core::causal_attention(q, keys, values, scale, 0.0, 0)
    } else {
        mlxcel_core::layers::attention(q, keys, values, scale, None, 0.0, 0)
    }
}

/// mlx-vlm `_transformers_eager_attention` for `q` `[B, H, L, D]` against
/// `keys` / `values` `[B, KVH, S, D]`. `causal` masks key `j` from query `i`
/// when `j > i + (S - L)`.
pub(crate) fn eager_attention(
    q: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    causal: bool,
) -> UniquePtr<MlxArray> {
    let q_shape = mlxcel_core::array_shape(q);
    let k_shape = mlxcel_core::array_shape(keys);
    let (heads, query_len) = (q_shape[1], q_shape[2]);
    let (kv_heads, key_len) = (k_shape[1], k_shape[2]);
    let (keys, values) = if kv_heads != heads {
        let repeats = heads / kv_heads;
        (
            mlxcel_core::repeat(keys, repeats, 1),
            mlxcel_core::repeat(values, repeats, 1),
        )
    } else {
        (mlxcel_core::copy(keys), mlxcel_core::copy(values))
    };
    let qf = mlxcel_core::astype(q, dtype::FLOAT32);
    let kf = mlxcel_core::astype(&keys, dtype::FLOAT32);
    let kt = mlxcel_core::transpose_axes(&kf, &[0, 1, 3, 2]);
    let scores = mlxcel_core::multiply_scalar(&mlxcel_core::matmul(&qf, &kt), scale);
    let scores = if causal {
        let q_pos = mlxcel_core::arange_i32(key_len - query_len, key_len, 1);
        let q_pos = mlxcel_core::reshape(&q_pos, &[query_len, 1]);
        let k_pos = mlxcel_core::reshape(&mlxcel_core::arange_i32(0, key_len, 1), &[1, key_len]);
        let visible = mlxcel_core::less_equal(&k_pos, &q_pos);
        let visible = mlxcel_core::reshape(&visible, &[1, 1, query_len, key_len]);
        let neg = mlxcel_core::full_f32(&[], f32::MIN, dtype::FLOAT32);
        mlxcel_core::where_cond(&visible, &scores, &neg)
    } else {
        scores
    };
    let weights = mlxcel_core::softmax(&scores, -1);
    let weights = mlxcel_core::astype(&weights, mlxcel_core::array_dtype(q));
    mlxcel_core::matmul(&weights, &values)
}
