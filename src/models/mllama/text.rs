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

//! Llama 3.2 Vision text backbone with interleaved gated cross-attention.
//!
//! Faithful port of
//! `references/mlx-vlm/mlx_vlm/models/mllama/language.py`.
//!
//! The backbone is a standard Llama-3 decoder in which the layers listed in
//! `cross_attention_layers` are replaced by [`MllamaCrossAttentionDecoderLayer`]
//! adapters that attend to the vision tower's features. Self-attention layers
//! are the ordinary Llama-3 block, so they reuse
//! [`crate::models::llama3::TransformerBlock`] verbatim (fused QKV, plain RoPE
//! with `base = rope_theta`). The cross-attention adapters add per-head
//! `q_norm`/`k_norm` (RMSNorm over `head_dim`) and two learned `tanh` gates on
//! the attention and MLP residual branches.

use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear, attention_from_ptr};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::config::MllamaTextConfig;
use crate::models::llama3::{MLP, ModelArgs, TransformerBlock};
pub use crate::vision::mllama_image_state::CrossKvSlot;

/// One request's image inputs to the cross-attention layers.
///
/// `kv[layer_idx]` is that layer's fill-once projected key/value derived from
/// `states`; the first forward fills it and every later step reuses it. The
/// slots belong to the request (they live in its
/// [`crate::vision::mllama_image_state::MllamaImageState`]), so a new request
/// or a new image never sees a stale projection (#2567).
pub struct CrossAttentionInput<'a> {
    /// `[B, kv_len, hidden]` projected vision features.
    pub states: &'a MlxArray,
    /// One slot per decoder layer index (self-attention layers stay `None`).
    pub kv: &'a mut [CrossKvSlot],
    /// Optional `[B, 1, q_len, kv_len]` additive cross-attention mask.
    pub mask: Option<&'a MlxArray>,
    /// Optional `[B, 1, q_len, 1]` mask zeroing rows with no visible image.
    pub full_text_row_masked_out_mask: Option<&'a MlxArray>,
}

impl<'a> CrossAttentionInput<'a> {
    /// Image states with no masks and the request's K/V slots.
    pub fn new(states: &'a MlxArray, kv: &'a mut [CrossKvSlot]) -> Self {
        Self {
            states,
            kv,
            mask: None,
            full_text_row_masked_out_mask: None,
        }
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

fn load_rms_norm(weights: &WeightMap, prefix: &str, eps: f32) -> Result<RMSNorm, String> {
    Ok(RMSNorm::new(
        get_weight_copy(weights, &format!("{prefix}.weight"))?,
        eps,
    ))
}

/// Gated cross-attention: queries come from the text stream, keys/values from
/// the projected vision features (`cross_attention_states`). Mirrors
/// `MllamaTextCrossAttention` in the reference.
pub struct MllamaTextCrossAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl MllamaTextCrossAttention {
    fn from_weights(
        weights: &WeightMap,
        config: &MllamaTextConfig,
        prefix: &str,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, String> {
        let head_dim = config.head_dim() as i32;
        Ok(Self {
            q_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.q_proj"),
                group_size,
                bits,
            )?,
            k_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.k_proj"),
                group_size,
                bits,
            )?,
            v_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.v_proj"),
                group_size,
                bits,
            )?,
            o_proj: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.o_proj"),
                group_size,
                bits,
            )?,
            q_norm: load_rms_norm(weights, &format!("{prefix}.q_norm"), config.rms_norm_eps)?,
            k_norm: load_rms_norm(weights, &format!("{prefix}.k_norm"), config.rms_norm_eps)?,
            num_heads: config.num_attention_heads as i32,
            num_kv_heads: config.num_key_value_heads as i32,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    /// Project the fixed image `cross_states` into the per-head cross-attention
    /// key and value: `k_proj`/`v_proj` then reshape to
    /// `[b, kv_len, num_kv_heads, head_dim]`, transpose to
    /// `[b, num_kv_heads, kv_len, head_dim]`, and apply `k_norm` to the key.
    ///
    /// `b` is the text batch size (`hidden_states.shape[0]`), which equals
    /// `cross_states.shape[0]`. The result depends only on the (fixed) image
    /// features and this layer's weights, never on the per-step text query, so
    /// [`Self::forward`] computes it once into the request's slot.
    fn compute_kv(
        &self,
        cross_states: &MlxArray,
        b: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let kv_len = mlxcel_core::array_shape(cross_states)[1];
        let key = self.k_proj.forward(cross_states);
        let key = mlxcel_core::reshape(&key, &[b, kv_len, self.num_kv_heads, self.head_dim]);
        let key = mlxcel_core::transpose_axes(&key, &[0, 2, 1, 3]);
        let key = self.k_norm.forward(&key);

        let value = self.v_proj.forward(cross_states);
        let value = mlxcel_core::reshape(&value, &[b, kv_len, self.num_kv_heads, self.head_dim]);
        let value = mlxcel_core::transpose_axes(&value, &[0, 2, 1, 3]);
        (key, value)
    }

    /// `hidden_states`: `[B, q_len, hidden]`.
    /// `cross_states`: `[B, kv_len, hidden]` projected vision features.
    /// `mask`: optional `[B, 1, q_len, kv_len]` additive cross-attention mask.
    /// `cross_kv`: the request's fill-once slot for this layer's projected
    /// key/value. The image features do not change during a generation, so the
    /// projection is computed on the first forward and reused on every later
    /// decode step. The slot lives and dies with the request's image state, so
    /// a new image starts from an empty slot (#2567). Mirrors the fill-once
    /// cross-attention KV cache in the mlx-vlm reference
    /// (`cross_attention_states` fill path followed by `cache.fetch()`).
    fn forward(
        &self,
        hidden_states: &MlxArray,
        cross_states: &MlxArray,
        mask: Option<&MlxArray>,
        cross_kv: &mut CrossKvSlot,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden_states);
        let b = shape[0];
        let q_len = shape[1];

        // Query from the text stream, per-head RMSNorm over head_dim.
        let query = self.q_proj.forward(hidden_states);
        let query = mlxcel_core::reshape(&query, &[b, q_len, self.num_heads, self.head_dim]);
        let query = mlxcel_core::transpose_axes(&query, &[0, 2, 1, 3]);
        let query = self.q_norm.forward(&query);

        // Key/Value from the vision features are identical on every decode step
        // (the image is fixed), so compute them once into the request's slot
        // and reuse them afterwards.
        if cross_kv.is_none() {
            *cross_kv = Some(self.compute_kv(cross_states, b));
        }
        let (key, value) = cross_kv
            .as_ref()
            .expect("cross-attention KV slot filled above");
        // Deref-coerce the cached UniquePtr handles to &MlxArray for the kernel.
        let key: &MlxArray = key;
        let value: &MlxArray = value;

        let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
        // GQA is handled inside the shared attention kernel (num_heads vs
        // num_kv_heads). Cross-attention is never causal.
        let attn = unsafe { attention_from_ptr(&query, key, value, self.scale, mask_ptr, 0.0, 0) };

        let attn = mlxcel_core::transpose_axes(&attn, &[0, 2, 1, 3]);
        let attn = mlxcel_core::reshape(&attn, &[b, q_len, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn)
    }
}

/// A gated cross-attention decoder layer (`MllamaCrossAttentionDecoderLayer`).
pub struct MllamaCrossAttentionDecoderLayer {
    input_layernorm: RMSNorm,
    cross_attn: MllamaTextCrossAttention,
    post_attention_layernorm: RMSNorm,
    mlp: MLP,
    attn_gate: UniquePtr<MlxArray>,
    mlp_gate: UniquePtr<MlxArray>,
}

impl MllamaCrossAttentionDecoderLayer {
    fn from_weights(
        weights: &WeightMap,
        config: &MllamaTextConfig,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_idx}");
        let group_size = args.group_size();
        let bits = args.bits();
        Ok(Self {
            input_layernorm: load_rms_norm(
                weights,
                &format!("{prefix}.input_layernorm"),
                config.rms_norm_eps,
            )?,
            cross_attn: MllamaTextCrossAttention::from_weights(
                weights,
                config,
                &format!("{prefix}.cross_attn"),
                group_size,
                bits,
            )?,
            post_attention_layernorm: load_rms_norm(
                weights,
                &format!("{prefix}.post_attention_layernorm"),
                config.rms_norm_eps,
            )?,
            mlp: MLP::from_weights(weights, args, &format!("{prefix}.mlp"))?,
            attn_gate: get_weight_copy(weights, &format!("{prefix}.cross_attn_attn_gate"))?,
            mlp_gate: get_weight_copy(weights, &format!("{prefix}.cross_attn_mlp_gate"))?,
        })
    }

    /// Forward with vision cross-attention state.
    ///
    /// When `cross` is `None` (a text-only request with no image), the layer
    /// is a pass-through: with no image features to attend to there is nothing
    /// for cross-attention to contribute. This matches HuggingFace
    /// `MllamaForConditionalGeneration`, which skips the cross-attention block
    /// when `cross_attention_states is None` and the cache is empty.
    fn forward(
        &self,
        hidden_states: &MlxArray,
        cross: Option<(
            &MlxArray,
            Option<&MlxArray>,
            Option<&MlxArray>,
            &mut CrossKvSlot,
        )>,
    ) -> UniquePtr<MlxArray> {
        let Some((cross_states, cross_mask, full_text_row_masked_out_mask, cross_kv)) = cross
        else {
            return mlxcel_core::copy(hidden_states);
        };

        // Gated cross-attention branch: h = h + tanh(attn_gate) * attn(norm(h)).
        let normed = self.input_layernorm.forward(hidden_states);
        let attn = self
            .cross_attn
            .forward(&normed, cross_states, cross_mask, cross_kv);
        let attn_gate = mlxcel_core::tanh(&self.attn_gate);
        let gated_attn = mlxcel_core::multiply(&attn_gate, &attn);
        let hidden_states = mlxcel_core::add(hidden_states, &gated_attn);

        // Gated MLP branch, optionally zeroing rows with no visible image.
        let normed = self.post_attention_layernorm.forward(&hidden_states);
        let mut mlp_out = self.mlp.forward(&normed);
        if let Some(row_mask) = full_text_row_masked_out_mask {
            // row_mask: [B, 1, q_len, 1] -> [B, q_len, 1], broadcasts over hidden.
            let row_mask = mlxcel_core::squeeze_axis(row_mask, 1);
            mlp_out = mlxcel_core::multiply(&row_mask, &mlp_out);
        }
        let mlp_gate = mlxcel_core::tanh(&self.mlp_gate);
        let gated_mlp = mlxcel_core::multiply(&mlp_gate, &mlp_out);
        mlxcel_core::add(&hidden_states, &gated_mlp)
    }
}

/// One decoder layer: either a standard Llama-3 self-attention block or a gated
/// cross-attention adapter.
enum TextLayer {
    SelfAttn(Box<TransformerBlock>),
    Cross(Box<MllamaCrossAttentionDecoderLayer>),
}

/// The interleaved self/cross-attention text model (`MllamaTextModel` +
/// `LanguageModel` head from the reference, fused into one struct).
pub struct MllamaTextModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<TextLayer>,
    norm: RMSNorm,
    lm_head: UnifiedLinear,
    num_layers: usize,
}

impl MllamaTextModel {
    pub fn from_weights(weights: &WeightMap, config: &MllamaTextConfig) -> Result<Self, String> {
        let args = config.to_llama3_args();
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            group_size,
            bits,
            args.vocab_size,
            args.hidden_size,
        )?;

        // Resolved once for the decoder. `TransformerBlock::from_weights`
        // resolves per call, which on a 40-layer Llama 3.2 Vision decoder is 40
        // `powf` loops and 40 separate blocking MLX evals at load; the table is
        // the same one for every self-attention layer. The cross-attention
        // layers apply no RoPE at all, so they take no table.
        let rope = args.rope_scaling_kind();
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            if config.is_cross_attention_layer(idx) {
                layers.push(TextLayer::Cross(Box::new(
                    MllamaCrossAttentionDecoderLayer::from_weights(weights, config, &args, idx)?,
                )));
            } else {
                layers.push(TextLayer::SelfAttn(Box::new(
                    TransformerBlock::from_weights_with_rope(weights, &args, idx, &rope)?,
                )));
            }
        }

        let norm = load_rms_norm(weights, "model.norm", config.rms_norm_eps)?;
        let lm_head = if config.tie_word_embeddings {
            UnifiedLinear::from_weights_with_input_width(
                weights,
                "model.embed_tokens",
                group_size,
                bits,
                args.hidden_size,
            )?
        } else {
            UnifiedLinear::from_weights_with_input_width(
                weights,
                "lm_head",
                group_size,
                bits,
                args.hidden_size,
            )?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            num_layers: config.num_hidden_layers,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers).map(|_| KVCache::new()).collect()
    }

    pub fn embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// Full forward with optional vision cross-attention state.
    ///
    /// - `input_embeds` overrides `input_ids` when present (VLM inject path).
    /// - Self-attention layers consume `caches[i]` and `mask`.
    /// - Cross-attention layers consume `cross` (the request's image states,
    ///   masks and per-layer K/V slots); their `caches[i]` slot is left unused.
    ///   With `cross == None` they are the identity (text-only request).
    pub fn forward(
        &self,
        input_ids: Option<&MlxArray>,
        input_embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        cross: Option<CrossAttentionInput<'_>>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeds, caches, mask, cross, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    /// Self-attention and cross-attention layers run over the whole input
    /// either way.
    pub(crate) fn forward_rows(
        &self,
        input_ids: Option<&MlxArray>,
        input_embeds: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        cross: Option<CrossAttentionInput<'_>>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = match (input_embeds, input_ids) {
            (Some(embeds), _) => mlxcel_core::copy(embeds),
            (None, Some(ids)) => self.embed_tokens.forward(ids),
            (None, None) => panic!("MllamaTextModel::forward requires input_ids or input_embeds"),
        };
        let mut cross = cross;
        if let Some(cross) = cross.as_ref() {
            assert_eq!(
                cross.kv.len(),
                self.layers.len(),
                "Mllama image state must carry one cross-attention K/V slot per decoder layer"
            );
        }

        for (i, layer) in self.layers.iter().enumerate() {
            h = match layer {
                TextLayer::SelfAttn(block) => block.forward(&h, &mut caches[i], mask),
                TextLayer::Cross(layer) => layer.forward(
                    &h,
                    cross.as_mut().map(|cross| {
                        (
                            cross.states,
                            cross.mask,
                            cross.full_text_row_masked_out_mask,
                            &mut cross.kv[i],
                        )
                    }),
                ),
            };
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// Native batched decode for text-only Mllama requests.
    ///
    /// Cross-attention layers are exact identities while no image state is
    /// installed, so only the ordinary Llama self-attention layers advance
    /// their cache slots; cross-attention keeps its layer-indexed dummy slots
    /// unchanged. The shared implementation batches norms, projections and
    /// MLPs while [`forward_split_attention`](mlxcel_core::batched_decode::forward_split_attention)
    /// preserves each row's independent KV history.
    pub(crate) fn forward_batched_text_only(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let batch = batch_caches.len();
        let mut h = self.embed_tokens.forward(input_ids);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let TextLayer::SelfAttn(block) = layer {
                let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                    batch_caches,
                    "Mllama",
                    layer_idx,
                );
                h = block.forward_batched(&h, &mut layer_caches, mask);
            }
        }

        let h = self.norm.forward(&h);
        let logits = self.lm_head.forward(&h);
        debug_assert_eq!(mlxcel_core::array_shape(&logits)[0], batch as i32);
        logits
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{CrossKvSlot, MllamaTextConfig, MllamaTextCrossAttention, MllamaTextModel};
    use mlxcel_core::weights::WeightMap;
    use mlxcel_core::{MlxArray, UniquePtr};

    // Tiny cross-attention layer dimensions (2 heads, 1 KV head, head_dim 2).
    const HIDDEN: i32 = 4;
    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const HEAD_DIM: i32 = HIDDEN / HEADS; // 2
    const B: i32 = 1;
    const Q_LEN: i32 = 3;
    const KV_LEN: i32 = 5; // vision cross-attention key/value length

    fn tiny_config() -> MllamaTextConfig {
        serde_json::from_str(
            r#"{
                "model_type": "mllama",
                "hidden_size": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "rms_norm_eps": 1e-5
            }"#,
        )
        .expect("tiny mllama text config")
    }

    /// Deterministic pseudo-random fill in roughly `[-0.5, 0.5]`.
    fn fill(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 131 + seed * 977 + 7) % 251) as f32 / 251.0 - 0.5)
            .collect()
    }

    fn put(map: &mut WeightMap, key: &str, shape: &[i32], seed: usize) {
        let n: i32 = shape.iter().product();
        map.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&fill(n as usize, seed), shape),
        );
    }

    fn put_const(map: &mut WeightMap, key: &str, shape: &[i32], value: f32) {
        let n: i32 = shape.iter().product();
        map.insert(
            key.to_string(),
            mlxcel_core::from_slice_f32(&vec![value; n as usize], shape),
        );
    }

    /// Dense (unquantized) weights for a single cross-attention layer under the
    /// `cross_attn` prefix.
    fn cross_attn_weights() -> WeightMap {
        let mut w = WeightMap::new();
        let q = HEADS * HEAD_DIM; // 4
        let kv = KV_HEADS * HEAD_DIM; // 2
        put(&mut w, "cross_attn.q_proj.weight", &[q, HIDDEN], 1);
        put(&mut w, "cross_attn.k_proj.weight", &[kv, HIDDEN], 2);
        put(&mut w, "cross_attn.v_proj.weight", &[kv, HIDDEN], 3);
        put(&mut w, "cross_attn.o_proj.weight", &[HIDDEN, q], 4);
        put_const(&mut w, "cross_attn.q_norm.weight", &[HEAD_DIM], 1.0);
        put_const(&mut w, "cross_attn.k_norm.weight", &[HEAD_DIM], 1.0);
        w
    }

    fn build_layer(config: &MllamaTextConfig) -> MllamaTextCrossAttention {
        let args = config.to_llama3_args();
        MllamaTextCrossAttention::from_weights(
            &cross_attn_weights(),
            config,
            "cross_attn",
            args.group_size(),
            args.bits(),
        )
        .expect("build tiny cross-attention layer")
    }

    fn tiny_batched_config() -> MllamaTextConfig {
        serde_json::from_value(serde_json::json!({
            "model_type": "mllama",
            "vocab_size": 32,
            "hidden_size": HIDDEN,
            "intermediate_size": 8,
            "num_hidden_layers": 3,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "cross_attention_layers": [1]
        }))
        .expect("tiny batched Mllama text config parses")
    }

    /// Nontrivial self/cross/self text tower shared with the wrapper tests.
    pub(crate) fn tiny_batched_model() -> MllamaTextModel {
        let config = tiny_batched_config();
        let mut weights = WeightMap::new();
        put(
            &mut weights,
            "model.embed_tokens.weight",
            &[32, HIDDEN],
            101,
        );

        for (layer, seed) in [(0, 110), (2, 210)] {
            let prefix = format!("model.layers.{layer}");
            put_const(
                &mut weights,
                &format!("{prefix}.input_layernorm.weight"),
                &[HIDDEN],
                1.0,
            );
            put_const(
                &mut weights,
                &format!("{prefix}.post_attention_layernorm.weight"),
                &[HIDDEN],
                1.0,
            );
            put(
                &mut weights,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &[HEADS * HEAD_DIM, HIDDEN],
                seed,
            );
            for (name, projection_seed) in [("k_proj", seed + 1), ("v_proj", seed + 2)] {
                put(
                    &mut weights,
                    &format!("{prefix}.self_attn.{name}.weight"),
                    &[KV_HEADS * HEAD_DIM, HIDDEN],
                    projection_seed,
                );
            }
            put(
                &mut weights,
                &format!("{prefix}.self_attn.o_proj.weight"),
                &[HIDDEN, HEADS * HEAD_DIM],
                seed + 3,
            );
            for (name, projection_seed) in [("gate_proj", seed + 4), ("up_proj", seed + 5)] {
                put(
                    &mut weights,
                    &format!("{prefix}.mlp.{name}.weight"),
                    &[8, HIDDEN],
                    projection_seed,
                );
            }
            put(
                &mut weights,
                &format!("{prefix}.mlp.down_proj.weight"),
                &[HIDDEN, 8],
                seed + 6,
            );
        }

        let prefix = "model.layers.1";
        put_const(
            &mut weights,
            &format!("{prefix}.input_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        put_const(
            &mut weights,
            &format!("{prefix}.post_attention_layernorm.weight"),
            &[HIDDEN],
            1.0,
        );
        for (name, shape, seed) in [
            ("q_proj", vec![HEADS * HEAD_DIM, HIDDEN], 310),
            ("k_proj", vec![KV_HEADS * HEAD_DIM, HIDDEN], 311),
            ("v_proj", vec![KV_HEADS * HEAD_DIM, HIDDEN], 312),
            ("o_proj", vec![HIDDEN, HEADS * HEAD_DIM], 313),
        ] {
            put(
                &mut weights,
                &format!("{prefix}.cross_attn.{name}.weight"),
                &shape,
                seed,
            );
        }
        put_const(
            &mut weights,
            &format!("{prefix}.cross_attn.q_norm.weight"),
            &[HEAD_DIM],
            1.0,
        );
        put_const(
            &mut weights,
            &format!("{prefix}.cross_attn.k_norm.weight"),
            &[HEAD_DIM],
            1.0,
        );
        for (name, seed) in [("gate_proj", 314), ("up_proj", 315)] {
            put(
                &mut weights,
                &format!("{prefix}.mlp.{name}.weight"),
                &[8, HIDDEN],
                seed,
            );
        }
        put(
            &mut weights,
            &format!("{prefix}.mlp.down_proj.weight"),
            &[HIDDEN, 8],
            316,
        );
        put_const(
            &mut weights,
            &format!("{prefix}.cross_attn_attn_gate"),
            &[1],
            0.75,
        );
        put_const(
            &mut weights,
            &format!("{prefix}.cross_attn_mlp_gate"),
            &[1],
            -0.6,
        );

        put_const(&mut weights, "model.norm.weight", &[HIDDEN], 1.0);
        put(&mut weights, "lm_head.weight", &[32, HIDDEN], 401);
        MllamaTextModel::from_weights(&weights, &config).expect("tiny batched Mllama model builds")
    }

    fn prefill(model: &MllamaTextModel, prompt: &[i32]) -> Vec<mlxcel_core::layers::KVCache> {
        let mut caches = model.make_caches();
        let input = mlxcel_core::from_slice_i32(prompt, &[1, prompt.len() as i32]);
        let logits = model.forward(Some(&input), None, &mut caches, None, None);
        mlxcel_core::eval(&logits);
        caches
    }

    #[test]
    fn text_only_native_batch_matches_three_unequal_histories_with_cross_identity() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = tiny_batched_model();
        let prompts: [&[i32]; 3] = [&[1, 2], &[3, 4, 5, 6], &[7, 8, 9, 10, 11, 12]];
        let next = [13, 14, 15];

        let expected: Vec<UniquePtr<MlxArray>> = prompts
            .iter()
            .zip(next)
            .map(|(prompt, token)| {
                let mut caches = prefill(&model, prompt);
                let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
                let logits = model.forward(Some(&input), None, &mut caches, None, None);
                mlxcel_core::eval(&logits);
                logits
            })
            .collect();

        let mut caches: Vec<Vec<mlxcel_core::layers::KVCache>> = prompts
            .iter()
            .map(|prompt| prefill(&model, prompt))
            .collect();
        let before: Vec<Vec<i32>> = caches
            .iter()
            .map(|layers| layers.iter().map(|cache| cache.offset).collect())
            .collect();
        let input = mlxcel_core::from_slice_i32(&next, &[3, 1]);
        let actual = {
            let mut rows: Vec<&mut [mlxcel_core::layers::KVCache]> =
                caches.iter_mut().map(Vec::as_mut_slice).collect();
            model.forward_batched_text_only(&input, &mut rows, None)
        };
        mlxcel_core::eval(&actual);

        for (row, expected) in expected.iter().enumerate() {
            let actual_row =
                mlxcel_core::slice(&actual, &[row as i32, 0, 0], &[row as i32 + 1, 1, 32]);
            assert!(
                mlxcel_core::item_bool(&mlxcel_core::allclose(&actual_row, expected, 1e-4, 1e-4)),
                "Mllama text-only native row {row} differs from its independent forward"
            );
            for layer in [0, 2] {
                assert_eq!(caches[row][layer].offset, before[row][layer] + 1);
            }
            assert_eq!(
                caches[row][1].offset, before[row][1],
                "the text-only cross-attention identity must not mutate its unused cache"
            );
        }
    }

    fn hidden_states() -> UniquePtr<MlxArray> {
        mlxcel_core::from_slice_f32(
            &fill((B * Q_LEN * HIDDEN) as usize, 20),
            &[B, Q_LEN, HIDDEN],
        )
    }

    fn cross_states(seed: usize) -> UniquePtr<MlxArray> {
        mlxcel_core::from_slice_f32(
            &fill((B * KV_LEN * HIDDEN) as usize, seed),
            &[B, KV_LEN, HIDDEN],
        )
    }

    /// Max absolute elementwise difference between two arrays.
    fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        let diff = mlxcel_core::subtract(a, b);
        let m = mlxcel_core::max_all(&mlxcel_core::abs(&diff));
        mlxcel_core::eval(&m);
        mlxcel_core::item_f32(&m)
    }

    /// Pure memoization: the key/value the forward pass fills into the
    /// request's slot must be byte-identical to a fresh recompute from the same
    /// `cross_states`. This is the correctness guarantee for reusing the slot
    /// across decode steps (greedy output cannot change, because cached K/V ==
    /// recomputed K/V).
    #[test]
    fn cached_cross_kv_equals_fresh_recompute() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let config = tiny_config();
        let layer = build_layer(&config);
        let h = hidden_states();
        let cross = cross_states(42);

        // The slot is empty until the first forward fills it.
        let mut slot: CrossKvSlot = None;
        let _ = layer.forward(&h, &cross, None, &mut slot);
        assert!(slot.is_some());

        // A fresh recompute from the same features must match exactly.
        let (fresh_key, fresh_value) = layer.compute_kv(&cross, B);
        let (cached_key, cached_value) = slot.as_ref().expect("slot filled above");
        assert_eq!(
            max_abs_diff(cached_key, &fresh_key),
            0.0,
            "cached key must be byte-identical to a fresh recompute"
        );
        assert_eq!(
            max_abs_diff(cached_value, &fresh_value),
            0.0,
            "cached value must be byte-identical to a fresh recompute"
        );
    }

    /// A new image comes with a fresh slot, and the next forward builds the
    /// key/value from the new features instead of reusing the stale ones.
    #[test]
    fn cross_states_change_invalidates_cache() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let config = tiny_config();
        let layer = build_layer(&config);
        let h = hidden_states();
        let cross_a = cross_states(42);
        let cross_b = cross_states(99);

        // Fill from image A and confirm the slot matches A.
        let mut slot_a: CrossKvSlot = None;
        let _ = layer.forward(&h, &cross_a, None, &mut slot_a);
        let (a_key, _) = layer.compute_kv(&cross_a, B);
        {
            let (cached_key, _) = slot_a.as_ref().expect("slot filled from A");
            assert_eq!(max_abs_diff(cached_key, &a_key), 0.0);
        }

        // A new image state starts from an empty slot (MllamaImageState::new).
        let mut slot_b: CrossKvSlot = None;
        let _ = layer.forward(&h, &cross_b, None, &mut slot_b);
        let (b_key, _) = layer.compute_kv(&cross_b, B);
        let (cached_key, _) = slot_b.as_ref().expect("slot filled from B");
        assert_eq!(
            max_abs_diff(cached_key, &b_key),
            0.0,
            "the rebuilt cache must match image B"
        );
        assert!(
            max_abs_diff(cached_key, &a_key) > 1e-3,
            "a new image must produce a different cached key, not a stale one"
        );
    }

    // --- Real-tile cross-states equivalence (issue #527 perf follow-up). ---
    //
    // The reference masks every padding-tile position out of the text
    // cross-attention with an additive -1e9 (`cross_attention_mask` derived
    // from the per-image `num_tiles`). `exp(logit - 1e9)` underflows to
    // exactly 0.0, so those positions add exact zeros to the softmax numerator
    // and denominator: attending over the REAL-tile rows alone is the same
    // computation. These tests pin that equivalence, which is what licenses
    // `MllamaVLModel` to drop the padding-tile rows from
    // `cross_attention_states` instead of threading a reference-style mask.
    // Two of the three pin it at the byte level; the ragged case tolerates a
    // last-bit f32 reassociation artifact for the reason spelled out on it.

    /// `[1, rows, HIDDEN]` cross-states with identifiable per-row content.
    fn cross_rows(rows: i32, seed: usize) -> UniquePtr<MlxArray> {
        mlxcel_core::from_slice_f32(&fill((rows * HIDDEN) as usize, seed), &[1, rows, HIDDEN])
    }

    /// Additive `[1, 1, Q_LEN, kv]` mask: 0 everywhere, -1e9 on `masked` keys
    /// (the reference's padding-tile columns).
    fn additive_kv_mask(kv: i32, masked: &[i32]) -> UniquePtr<MlxArray> {
        let mut vals = vec![0.0f32; (Q_LEN * kv) as usize];
        for q in 0..Q_LEN {
            for &k in masked {
                vals[(q * kv + k) as usize] = -1e9;
            }
        }
        mlxcel_core::from_slice_f32(&vals, &[1, 1, Q_LEN, kv])
    }

    fn rows_slice(x: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray> {
        mlxcel_core::slice(x, &[0, start, 0], &[1, end, HIDDEN])
    }

    /// Single image, 1 real tile of 4 (2 patch rows per tile): attention over
    /// the real rows only is byte-identical to reference-masked attention over
    /// all rows, garbage padding-lane features included.
    #[test]
    fn real_tile_rows_match_reference_masked_full_rows() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let config = tiny_config();
        let layer = build_layer(&config);
        let h = hidden_states();

        // 4 tiles x 2 patches = 8 kv rows; rows 2..8 are padding-lane features
        // (arbitrary non-zero values, as the tower genuinely produces).
        let full = cross_rows(8, 42);
        let mask = additive_kv_mask(8, &[2, 3, 4, 5, 6, 7]);
        let masked_out = layer.forward(&h, &full, Some(&mask), &mut None);

        // The fill-once K/V slot belongs to one set of cross-states.
        let real_only = rows_slice(&full, 0, 2);
        let sliced_out = layer.forward(&h, &real_only, None, &mut None);

        assert_eq!(
            max_abs_diff(&masked_out, &sliced_out),
            0.0,
            "dropping the -1e9-masked padding-tile rows must be byte-identical"
        );
    }

    /// Bound for the ragged case below. The equivalence this file pins holds
    /// in exact arithmetic, but the ragged case reassociates an f32 reduction
    /// (see the test's comment), so it is bitwise-exact only up to a last-bit
    /// artifact. `1e-6` is ~5 orders of magnitude below the ~`1e-1` output
    /// scale, so it still fails loudly on a real masking or row-selection
    /// error while tolerating the reassociation.
    const RAGGED_REASSOCIATION_TOL: f32 = 1e-6;

    /// Ragged multi-image (media 0: 1 real tile of 2, media 1: 2 of 2):
    /// media-major concatenation of each image's real rows matches
    /// reference-masked attention over the full row set.
    #[test]
    fn ragged_real_tile_rows_match_reference_masked_full_rows() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let config = tiny_config();
        let layer = build_layer(&config);
        let h = hidden_states();

        // [media0 t0, media0 t1(pad), media1 t0, media1 t1] x 2 patches.
        let full = cross_rows(8, 77);
        let mask = additive_kv_mask(8, &[2, 3]);
        let masked_out = layer.forward(&h, &full, Some(&mask), &mut None);

        let media0 = rows_slice(&full, 0, 2);
        let media1 = rows_slice(&full, 4, 8);
        let sliced = mlxcel_core::concatenate(&media0, &media1, 1);
        let sliced_out = layer.forward(&h, &sliced, None, &mut None);

        // This is the one case in this file that is NOT bitwise-exact, and the
        // reason is the mask position, not the row selection. Its two siblings
        // mask a TRAILING run of keys, so every surviving key keeps its lane
        // position and the softmax denominator and value accumulation are
        // summed in the same association order on both sides. Those two stay
        // on `assert_eq!(..., 0.0)`. Here the masked columns are INTERIOR ({2, 3}
        // of 8), so the surviving keys sit at lanes {0,1,4,5,6,7} in the 8-wide
        // reduction but at {0..5} in the 6-wide one. f32 addition is not
        // associative, so the two orders differ in the last bit: the observed
        // difference on an Apple M1 Ultra is 2^-28, which is 0.25 ULP of the
        // largest output element. Masking still contributes exact zeros
        // (`exp(logit - 1e9)` underflows to 0.0); that premise is what the
        // trailing-mask siblings pin, and it is unaffected. Do not tighten
        // this back to exact equality; the equality holds in exact arithmetic,
        // which does not imply bitwise equality once lanes move inside a
        // parallel reduction, and the artifact is expected to vary with
        // hardware and kernel tiling.
        let diff = max_abs_diff(&masked_out, &sliced_out);
        assert!(
            diff <= RAGGED_REASSOCIATION_TOL,
            "ragged per-image selection must match the reference-masked full \
             attention to within {RAGGED_REASSOCIATION_TOL:e}, got {diff:e}"
        );
    }

    /// All tiles real: the all-zero reference mask is the no-mask computation;
    /// there is nothing to drop and no behavior change.
    #[test]
    fn full_tile_mask_is_the_unmasked_computation() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let config = tiny_config();
        let layer = build_layer(&config);
        let h = hidden_states();

        let full = cross_rows(8, 99);
        let mask = additive_kv_mask(8, &[]);
        let masked_out = layer.forward(&h, &full, Some(&mask), &mut None);

        let unmasked_out = layer.forward(&h, &full, None, &mut None);

        assert_eq!(
            max_abs_diff(&masked_out, &unmasked_out),
            0.0,
            "an all-zero mask must not perturb the attention output"
        );
    }

    /// A table or head that does not fit the config is a load error (issue #4451).
    #[test]
    fn a_module_that_does_not_fit_the_config_is_refused() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // No layers, so the map holds only the modules under test.
        let config: MllamaTextConfig = serde_json::from_str(
            r#"{"hidden_size": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 0, "vocab_size": 6, "tie_word_embeddings": false}"#,
        )
        .expect("config");
        let weights = || {
            let mut w = WeightMap::new();
            // The released table is padded by the image tokens.
            put(&mut w, "model.embed_tokens.weight", &[8, HIDDEN], 1);
            put(&mut w, "lm_head.weight", &[6, HIDDEN], 2);
            put_const(&mut w, "model.norm.weight", &[HIDDEN], 1.0);
            w
        };
        let build = |w: &WeightMap| MllamaTextModel::from_weights(w, &config).map(|_| ());
        build(&weights()).expect("a padded table loads");
        for (name, shape) in [
            ("model.embed_tokens.weight", [5, HIDDEN]),
            ("lm_head.weight", [6, HIDDEN / 2]),
        ] {
            let mut weights = weights();
            let zeros = mlxcel_core::zeros(&shape, mlxcel_core::dtype::FLOAT32);
            assert!(weights.insert(name.to_string(), zeros).is_some(), "{name}");
            let err = build(&weights).expect_err(name);
            assert!(err.contains(name), "{err}");
        }
    }
}
