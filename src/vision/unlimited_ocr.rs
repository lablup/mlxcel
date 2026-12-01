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

//! Unlimited-OCR Vision-Language Model wrapper.
//!
//! Both generations share the DeepSeek-OCR vision towers, projector and MoE
//! decoder weights. V1 retains the prompt plus a ring of decode keys; V2 uses
//! trained DASH routing and page-aware rotary coordinates instead. Neither
//! model exposes these caches through the generator's external KV cache.

use super::deepseekocr::DeepSeekOcrVlModel;
use super::unlimited_ocr_dash::{DashContext, DashParams, DashState, apply_rope};
use super::unlimited_ocr_dash_attention::{DashLayerCache, DashRouter};
use crate::models::deepseek::{Attention, TransformerBlock};
use crate::models::model_owned::ModelOwnedSequenceState;
use mlxcel_core::cache::{RingSlidingKVCache, SequenceId};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

struct DashRuntime {
    params: DashParams,
    routers: Vec<DashRouter>,
}

enum AttentionMode {
    Ring { window: i32 },
    Dash(Box<DashRuntime>),
}

enum SequenceCache {
    Ring(Vec<RingSlidingKVCache>),
    Dash {
        state: Option<Box<DashState>>,
        layers: Vec<DashLayerCache>,
        offset: i32,
    },
}

impl AttentionMode {
    // ModelOwnedSequenceState stores a vector per sequence. Use one entry for
    // the entire decoder: page coordinates advance once per step, not per layer.
    fn fresh_sequence(&self, layers: usize) -> Vec<SequenceCache> {
        vec![match self {
            Self::Ring { window } => SequenceCache::Ring(
                (0..layers)
                    .map(|_| RingSlidingKVCache::new(*window))
                    .collect(),
            ),
            Self::Dash(_) => SequenceCache::Dash {
                state: None,
                layers: (0..layers).map(|_| DashLayerCache::default()).collect(),
                offset: 0,
            },
        }]
    }
}

pub struct UnlimitedOcrVlModel {
    pub inner: DeepSeekOcrVlModel,
    mode: AttentionMode,
    sequence_state: ModelOwnedSequenceState<SequenceCache>,
}

impl UnlimitedOcrVlModel {
    #[must_use]
    pub fn new(inner: DeepSeekOcrVlModel, window: i32) -> Self {
        Self::with_mode(inner, AttentionMode::Ring { window })
    }

    pub(crate) fn new_dash(
        mut inner: DeepSeekOcrVlModel,
        params: DashParams,
        routers: Vec<DashRouter>,
    ) -> Self {
        assert_eq!(routers.len(), inner.text_model.layers.len());
        for layer in &mut inner.text_model.layers {
            if let crate::models::deepseek::FeedForward::MoE(moe) = &mut layer.feed_forward {
                moe.gate.precise_greedy = true;
            }
        }
        Self::with_mode(
            inner,
            AttentionMode::Dash(Box::new(DashRuntime { params, routers })),
        )
    }

    fn with_mode(inner: DeepSeekOcrVlModel, mode: AttentionMode) -> Self {
        let sequence_state =
            ModelOwnedSequenceState::new(mode.fresh_sequence(inner.text_model.layers.len()));
        Self {
            inner,
            mode,
            sequence_state,
        }
    }

    pub(crate) fn dash_page_token_id(&self) -> Option<i32> {
        match &self.mode {
            AttentionMode::Ring { .. } => None,
            AttentionMode::Dash(dash) => {
                (dash.params.page_token_id >= 0).then_some(dash.params.page_token_id)
            }
        }
    }

    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        embeds: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let tm = &self.inner.text_model;
        let mut h = match embeds {
            Some(e) => mlxcel_core::copy(e),
            None => tm.embed_tokens_forward(input_ids),
        };
        self.sequence_state.with_or_create_sequence_state(
            seq_id,
            || self.mode.fresh_sequence(tm.layers.len()),
            |sequence| {
                match (&self.mode, &mut sequence[0]) {
                    (AttentionMode::Ring { .. }, SequenceCache::Ring(caches)) => {
                        for (layer, cache) in tm.layers.iter().zip(caches) {
                            h = Self::block_forward(layer, &h, |normed| {
                                Self::ring_attention(&layer.self_attn, normed, cache)
                            });
                        }
                    }
                    (
                        AttentionMode::Dash(dash),
                        SequenceCache::Dash {
                            state,
                            layers,
                            offset,
                        },
                    ) => {
                        assert_eq!(
                            mlxcel_core::array_shape(&h)[0],
                            1,
                            "DASH supports batch size 1"
                        );
                        // Only the prefill reads ids on the host. Decode supplies the sampled
                        // id directly to the page-state graph, including generated PAGE tokens.
                        let state = state.get_or_insert_with(|| {
                            let ids = mlxcel_core::astype(input_ids, mlxcel_core::dtype::INT32);
                            let bytes = mlxcel_core::array_to_raw_bytes(&ids);
                            let prompt = bytes
                                .chunks_exact(4)
                                .map(|b| i32::from_ne_bytes(b.try_into().unwrap()))
                                .collect::<Vec<_>>();
                            Box::new(DashState::new(&prompt, &dash.params))
                        });
                        let ctx = state.build_context(
                            &dash.params,
                            input_ids,
                            *offset,
                            mlxcel_core::array_dtype(&h),
                        );
                        for (idx, (layer, cache)) in tm.layers.iter().zip(layers).enumerate() {
                            h = Self::block_forward(layer, &h, |normed| {
                                dash.attention(normed, layer, idx, cache, &ctx)
                            });
                        }
                        *offset += ctx.length;
                    }
                    _ => unreachable!("cache was initialized by this model's attention mode"),
                }
            },
        );
        let h = mlxcel_core::generate::select_row(h, row);
        tm.lm_head.forward(&tm.norm.forward(&h))
    }

    fn block_forward(
        layer: &TransformerBlock,
        x: &MlxArray,
        attention: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let attn_out = attention(&layer.input_layernorm.forward(x));
        let h = mlxcel_core::add(x, &attn_out);
        let normed = layer.post_attention_layernorm.forward(&h);
        let ff_out = layer.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    /// DeepSeek MHA attention against the ring cache.
    ///
    /// Mirrors [`Attention::forward`] but sources absolute RoPE positions and
    /// the attention K/V window from [`RingSlidingKVCache`]: Q and the fresh K
    /// are rotated at the cache's absolute offset, the fresh K/V is written into
    /// the ring (append during prefill/warmup, in-place overwrite once the
    /// window is full), and attention then runs over the full physical window
    /// (causal during prefill, maskless during single-token decode).
    fn ring_attention(
        attn: &Attention,
        x: &MlxArray,
        cache: &mut RingSlidingKVCache,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = attn.q_proj.forward(x);
        let k = attn.k_proj.forward(x);
        let v = attn.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, attn.num_heads, attn.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, attn.num_kv_heads, attn.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, attn.num_kv_heads, attn.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        // Absolute RoPE position for this step (kept increasing past the ring
        // window). Read before the write.
        let offset = cache.offset();
        let q = mlxcel_core::fast_rope(&q, attn.rope_dims, false, attn.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, attn.rope_dims, false, attn.rope_base, 1.0, offset);

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        let attn_out = if cache.prefill_causal(l) {
            // Prefill: standard causal masking over the retained prompt.
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, attn.scale, 0.0, 0)
        } else {
            // Single-token decode: attend over the whole physical window, no
            // mask (every retained entry is attendable).
            // SAFETY: null mask pointer selects the maskless attention path.
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &cache_k,
                    &cache_v,
                    attn.scale,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, attn.num_heads * attn.head_dim]);
        attn.o_proj.forward(&attn_out)
    }
}

impl DashRuntime {
    fn attention(
        &self,
        x: &MlxArray,
        layer: &TransformerBlock,
        idx: usize,
        cache: &mut DashLayerCache,
        ctx: &DashContext,
    ) -> UniquePtr<MlxArray> {
        let attn = &layer.self_attn;
        let heads = |projected: UniquePtr<MlxArray>, n_heads| {
            let split = mlxcel_core::reshape(&projected, &[1, ctx.length, n_heads, attn.head_dim]);
            mlxcel_core::transpose_axes(&split, &[0, 2, 1, 3])
        };
        let q = apply_rope(&heads(attn.q_proj.forward(x), attn.num_heads), ctx);
        let k = apply_rope(&heads(attn.k_proj.forward(x), attn.num_kv_heads), ctx);
        let v = heads(attn.v_proj.forward(x), attn.num_kv_heads);
        let router = &self.routers[idx];
        let (index_q, index_k) = router.project(x, layer.input_layernorm.eps);
        let out = cache.attend(
            &q,
            k,
            v,
            &apply_rope(&index_q, ctx),
            &apply_rope(&index_k, ctx),
            &router.head_cls,
            ctx.candidates.as_deref(),
            &self.params,
            idx,
            ctx.offset,
        );
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        attn.o_proj
            .forward(&mlxcel_core::reshape(&out, &[1, ctx.length, -1]))
    }
}

impl LanguageModel for UnlimitedOcrVlModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, None, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, None, None)
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, seq_id, None)
    }

    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, seq_id, None)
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
        Some(self.forward_rows(input_ids, input_embeddings, seq_id, Some(last_pos)))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.inner.text_model.embed_tokens_forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        // Both attention modes keep model-owned caches; reset the fallback internal set for a
        // fresh generation and hand back empty external caches for trait
        // compatibility (they are never written).
        self.sequence_state
            .replace_internal(self.mode.fresh_sequence(self.num_layers()));
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.inner.text_model.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![self.inner.eos_token_id]
    }

    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        // The image placeholder id must never be sampled during decode.
        vec![self.inner.image_token_id]
    }

    fn reset_runtime_state(&self) {
        self.sequence_state
            .replace_internal(self.mode.fresh_sequence(self.num_layers()));
    }

    fn prepare_sequence_state(&self, seq_id: SequenceId) {
        self.sequence_state
            .prepare_sequence_state(seq_id, self.mode.fresh_sequence(self.num_layers()));
    }

    fn release_sequence_state_by_id(&self, seq_id: SequenceId) {
        self.sequence_state.release_sequence_state(seq_id);
    }

    fn supports_padded_prefill(&self) -> bool {
        // Ring caches record the prefill boundary from the physical length;
        // appending padding tokens would corrupt that boundary, so opt out of
        // tile-aligned padded prefill (single-pass prefill only).
        false
    }

    fn supports_chunked_prefill(&self) -> bool {
        // The ring cache infers the prefill -> decode boundary from the first
        // single-token forward. A chunked prefill whose final chunk is one
        // token would misclassify that prompt token as the first decode token
        // and let the ring evict it, so force single-pass prefill. The OCR
        // image path already prefills in a single embeddings pass.
        false
    }

    fn supports_batching(&self) -> bool {
        // The OCR ring-cache runtime infers each request's prefill/decode
        // boundary from call shape and has no multi-row decode contract.
        false
    }
}

#[cfg(test)]
#[path = "unlimited_ocr_tests.rs"]
mod tests;
