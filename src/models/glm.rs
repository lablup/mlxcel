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

//! GLM (`glm`, `GlmForCausalLM`) model implementation using mlxcel-core
//!
//! The transformers port of ChatGLM-4 (`zai-org/glm-4-9b-chat-hf`,
//! `glm-4-9b-hf`) and the GLM-Edge chat models (`glm-edge-1.5b-chat`,
//! `glm-edge-4b-chat`). It is the GLM-4 (`glm4`) block without the two extra
//! post-norms, so the attention and the fused `gate_up_proj` MLP are the
//! `glm4` ones:
//! - Interleaved (traditional) RoPE over the first
//!   `partial_rotary_factor * head_dim` dimensions of each head
//! - Two RMSNorms per block (input, post_attention), pre-norm residuals
//! - Optional Q/K/V biases, loaded when the checkpoint carries them
//!
//! The config defaults are transformers' `GlmConfig` ones, not mlx-lm's. The
//! 9B configs omit `partial_rotary_factor`, and `GlmConfig` reads that as 0.5
//! (the original ChatGLM rotates half of each head); mlx-lm's `glm` module
//! rotates the full head instead. The GLM-Edge configs declare 1.0, where the
//! two agree.
//!
//! GLM-Edge-V (`zai-org/glm-edge-v-2b`, `glm-edge-v-5b`) also says `glm`,
//! with a `vision_config` and a SigLIP tower under `model.vision.*`. Only its
//! text decoder runs here: the tower is left unread on purpose (see
//! `ignored_vision_tower_tensors`) and images are not supported.

use crate::models::glm4::{Attention, MLP};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub vocab_size: usize,
    pub num_key_value_heads: usize,

    #[serde(default = "default_head_dim")]
    pub head_dim: usize,

    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    /// Fraction of each head that RoPE rotates. Absent means 0.5, as in
    /// transformers' `GlmConfig`.
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,

    /// Informational: the Q/K/V biases are loaded when the checkpoint has
    /// them, whatever this says.
    #[serde(default = "default_attention_bias")]
    pub attention_bias: bool,

    /// `None` when the checkpoint omits the field. mlx-lm defaults this to
    /// `true` while transformers defaults it to `false`, so an absent field is
    /// ambiguous and has to be resolved against the weights: `from_weights`
    /// uses the tied embedding when `lm_head.weight` is missing, and honours an
    /// explicit `false` even then (issue #3783).
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,

    /// Only the plain RoPE is implemented; [`ModelArgs::validate`] refuses any
    /// other `rope_scaling` type rather than run it unscaled.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// GLM-Edge-V's vision tower. Read only to say that the tower is ignored;
    /// see [`ModelArgs::has_vision_tower`].
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

/// Weight-name prefix of GLM-Edge-V's vision tower (SigLIP plus adapter).
pub(crate) const VISION_TOWER_PREFIX: &str = "model.vision.";

/// Number of GLM-Edge-V vision tower tensors in `weights`, none of which the
/// text decoder reads.
///
/// The decoder looks every weight up by name, so these tensors stay in the
/// map unread. The loaded arrays are lazy, so their data is never read from
/// disk, and they are dropped with the map once the model is built.
pub(crate) fn ignored_vision_tower_tensors(weights: &WeightMap) -> usize {
    weights
        .keys()
        .filter(|name| name.starts_with(VISION_TOWER_PREFIX))
        .count()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_head_dim() -> usize {
    128
}

fn default_rms_norm_eps() -> f32 {
    1.5625e-07
}

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_partial_rotary_factor() -> f32 {
    0.5
}

fn default_attention_bias() -> bool {
    true
}

fn default_max_position_embeddings() -> usize {
    131072
}

/// transformers' `GlmConfig` default: `<|endoftext|>`, `<|user|>`,
/// `<|observation|>` of the GLM-4 tokenizer.
const DEFAULT_EOS_TOKEN_IDS: [i32; 3] = [151329, 151336, 151338];

impl ModelArgs {
    /// Whether the config declares a vision tower (GLM-Edge-V). `null` and an
    /// empty object do not count, as in `detection::has_vision_config`.
    pub fn has_vision_tower(&self) -> bool {
        match &self.vision_config {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::Object(map)) => !map.is_empty(),
            Some(_) => true,
        }
    }

    /// Number of leading dimensions of each head that RoPE rotates.
    pub fn rope_dims(&self) -> usize {
        (self.partial_rotary_factor * self.head_dim as f32) as usize
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// The configured end-of-sequence ids, or the `GlmConfig` default when
    /// the config has none.
    pub fn eos_token_ids(&self) -> Result<Vec<i32>, String> {
        let ids = crate::loading::checked_eos_token_ids(self.eos_token_id.as_ref())?;
        Ok(if ids.is_empty() {
            DEFAULT_EOS_TOKEN_IDS.to_vec()
        } else {
            ids
        })
    }

    /// Refuse configs this port would run wrongly instead of failing later
    /// with a shape error or silently producing other logits.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(format!(
                "GLM: num_attention_heads ({}) and num_key_value_heads ({}) must be positive",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "GLM: num_attention_heads ({}) is not a multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if !(self.partial_rotary_factor.is_finite()
            && self.partial_rotary_factor > 0.0
            && self.partial_rotary_factor <= 1.0)
        {
            return Err(format!(
                "GLM: partial_rotary_factor must be in (0, 1], got {}",
                self.partial_rotary_factor
            ));
        }
        let rope_dims = self.rope_dims();
        if rope_dims == 0 || !rope_dims.is_multiple_of(2) {
            return Err(format!(
                "GLM: partial_rotary_factor {} gives {} rotary dimensions of head_dim {}; \
                 the interleaved RoPE needs a positive even count",
                self.partial_rotary_factor, rope_dims, self.head_dim
            ));
        }
        if let Some(scaling) = self.rope_scaling.as_ref().filter(|v| !v.is_null()) {
            let kind = scaling
                .get("rope_type")
                .or_else(|| scaling.get("type"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>");
            if kind != "default" {
                return Err(format!(
                    "GLM: rope_scaling type `{kind}` is not supported; only the default RoPE is"
                ));
            }
        }
        self.eos_token_ids()?;
        Ok(())
    }

    /// The same settings in the shape of the GLM-4 decoder's config, whose
    /// attention and MLP this model shares.
    fn glm4_args(&self) -> crate::models::glm4::ModelArgs {
        crate::models::glm4::ModelArgs {
            model_type: self.model_type.clone(),
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            intermediate_size: self.intermediate_size,
            num_attention_heads: self.num_attention_heads,
            vocab_size: self.vocab_size,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            partial_rotary_factor: self.partial_rotary_factor,
            attention_bias: self.attention_bias,
            rope_traditional: true,
            max_position_embeddings: self.max_position_embeddings,
            quantization: self
                .quantization
                .as_ref()
                .map(|q| crate::models::glm4::Quantization {
                    group_size: q.group_size,
                    bits: q.bits,
                }),
        }
    }
}

// Transformer Block with 2 RMSNorm layers.
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        let normed = self.post_attention_layernorm.forward(&h);
        let mlp_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp_out)
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let q = self.self_attn.q_proj.forward(&normed);
        let k = self.self_attn.k_proj.forward(&normed);
        let v = self.self_attn.v_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches, seq_len, 0, "GLM", layer_idx,
        );
        let attn = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );
        let attn = self.self_attn.o_proj.forward(&attn);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let mlp = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &mlp)
    }

    fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        glm4_args: &crate::models::glm4::ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn =
            Attention::from_weights(weights, glm4_args, &format!("{}.self_attn", prefix))?;
        let mlp = MLP::from_weights(weights, glm4_args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_attention_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, args.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_attention_norm_weight, args.rms_norm_eps),
        })
    }
}

// GLM Model.
pub struct GlmModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    /// `None` when `tie_word_embeddings` is set: the embedding is the head.
    pub lm_head: Option<UnifiedLinear>,
    pub eos_token_ids: Vec<i32>,
}

impl GlmModel {
    /// Forward pass through the entire model
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
        }
        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.norm.forward(&h);
        self.logits_from_hidden(&h)
    }

    /// LM head (or the tied embedding) over normalized hidden states.
    fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(h),
            None => self.embed_tokens.as_linear(h),
        }
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "GLM",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, layer_idx, mask);
        }
        let h = self.norm.forward(&h);
        self.logits_from_hidden(&h)
    }

    /// Create KV caches for all layers
    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    /// Load model from directory
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        let vision_tensors = ignored_vision_tower_tensors(weights);
        if args.has_vision_tower() || vision_tensors > 0 {
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| {
                eprintln!(
                    "mlxcel: GLM-Edge-V vision tower is not supported; loading the text decoder only \
                     and ignoring vision_config and {vision_tensors} `{VISION_TOWER_PREFIX}*` tensors"
                );
            });
        }
        let group_size = args.group_size();
        let bits = args.bits();
        let glm4_args = args.glm4_args();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(TransformerBlock::from_weights(
                weights, args, &glm4_args, i,
            )?);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // An absent field leaves the export ambiguous: mlx-lm writes MLX
        // checkpoints without `lm_head` by default, so read the weights too.
        // An explicit `false` still demands `lm_head`.
        let tie = match args.tie_word_embeddings {
            Some(declared) => declared,
            None => !weights.contains_key("lm_head.weight"),
        };
        let lm_head = if tie {
            None
        } else {
            Some(UnifiedLinear::from_weights(
                weights, "lm_head", group_size, bits,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids: args.eos_token_ids()?,
        })
    }
}

// Helper Functions.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

// LanguageModel trait implementation.
impl LanguageModel for GlmModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        GlmModel::forward(self, input_ids, caches, mask)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        Some(self.forward_rows(input_ids, caches, mask, Some(last_pos)))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        GlmModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches, mask)
        })
    }
}

#[cfg(test)]
#[path = "glm_tests.rs"]
mod tests;
