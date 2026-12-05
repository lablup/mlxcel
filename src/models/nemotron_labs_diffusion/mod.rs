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

//! Nemotron-Labs-Diffusion (`model_type: nemotron_labs_diffusion`).
//!
//! `nvidia/Nemotron-Labs-Diffusion-3B` (and the 8B / 14B siblings) is a
//! text-only language model trained for both autoregressive and
//! block-diffusion decoding. Its encoder is a Ministral 3 decoder stack (GQA,
//! SwiGLU, YaRN RoPE, the Llama 4 per-position attention scale) stored under
//! `encoder.*`, with an untied `diffusion_head` as the vocabulary projection
//! and a `mask_token_id` for the diffusion canvas. The reference is mlx-vlm's
//! `models/nemotron_labs_diffusion`.
//!
//! Two decode modes are ported:
//!
//! - **Autoregressive** (the checkpoint's `default_generation_mode: "ar"`,
//!   and the default here). The model is a causal Ministral 3 decoder, so the
//!   weights load into [`Ministral3Model`] (`encoder.` -> `model.`,
//!   `diffusion_head.` -> `lm_head.`) and the ordinary engine, batch scheduler
//!   and server drive it through [`Ministral3Wrapper`].
//! - **Block diffusion** (block length 32), mlx-vlm's `generate_blocks` with
//!   its default `native` confidence-threshold sampler. Each block starts
//!   with the autoregressive next token followed by mask tokens; every
//!   denoising step attends bidirectionally over the frozen prefix plus the
//!   block and reveals the masked positions whose chosen-token probability
//!   clears the threshold. See [`generate`].
//!
//! The reference's third mode, self-speculative decoding with the
//! `linear_spec_lora` adapter, is not ported; requesting it is an error.

pub mod generate;

use std::path::Path;

use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde::Deserialize;
use serde_json::Value;

use crate::models::ministral3::{
    self, Ministral3Model, Ministral3Wrapper, TransformerBlock, get_llama4_attn_scale,
};

pub use generate::{
    NldFinishReason, NldGenerateOptions, NldGenerationMode, NldGenerationStats, NldStepTrace,
};

/// Prefill chunk for the block-diffusion engine's eager attention. The
/// reference runs the prompt in one pass; chunking bounds the `[heads, chunk,
/// keys]` f32 score tensor. The arithmetic per row is the same, though a
/// row's rounding can differ with the matmul shapes.
pub(crate) const PREFILL_CHUNK: usize = 512;

/// Diffusion-specific fields of `config.json`, on top of the Ministral 3
/// decoder fields. Defaults are mlx-vlm's `ModelConfig` defaults.
#[derive(Debug, Clone, Deserialize)]
pub struct NldConfig {
    pub vocab_size: usize,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: i64,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
    #[serde(default = "default_generation_mode")]
    pub default_generation_mode: String,
    #[serde(default = "default_diffusion_steps")]
    pub default_diffusion_steps: usize,
    #[serde(default)]
    pub default_diffusion_threshold: Option<f32>,
    #[serde(default = "default_dlm_paradigm")]
    pub dlm_paradigm: String,
}

fn default_mask_token_id() -> i64 {
    100
}

fn default_generation_mode() -> String {
    "ar".to_string()
}

fn default_diffusion_steps() -> usize {
    32
}

fn default_dlm_paradigm() -> String {
    "bidirectional".to_string()
}

/// mlx-vlm's `ModelConfig.eos_token_id` default.
const DEFAULT_EOS_TOKEN_ID: i32 = 11;

impl NldConfig {
    /// `eos_token_id` as a list (an int, a list of ints, or the default 11).
    pub fn eos_token_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            Some(Value::Number(n)) => n.as_i64().map(|v| vec![v as i32]).unwrap_or_default(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_i64)
                .map(|v| v as i32)
                .collect(),
            _ => vec![DEFAULT_EOS_TOKEN_ID],
        }
    }
}

/// Turn a Nemotron-Labs-Diffusion `config.json` into the Ministral 3 config
/// the decoder stack loads from, plus the diffusion fields.
///
/// - `rope_parameters` falls back to `rope_scaling`, then to a default rope at
///   the top-level `rope_theta` (mlx-vlm `ModelConfig.__post_init__`); its
///   `rope_theta` defaults to the top-level one.
/// - Only `default` and `yarn` ropes are accepted, the two Ministral 3
///   implements.
/// - The reference applies the Llama 4 attention scale only when both
///   `llama_4_scaling_beta` and `original_max_position_embeddings` are set.
///   Otherwise the scale is 1, which is a zero beta here; a missing
///   `original_max_position_embeddings` takes mlx-lm's YaRN default of 4096.
/// - Every layer is full attention: the reference ignores `sliding_window`
///   and `layer_types`, so both are dropped.
/// - `attention_bias` and `mlp_bias` must be false (every published
///   checkpoint): the reference supports projection biases, the Ministral 3
///   decoder does not load them.
pub fn normalize_config(raw: &Value) -> Result<(ministral3::ModelArgs, NldConfig), String> {
    let mut cfg = raw.clone();
    let obj = cfg
        .as_object_mut()
        .ok_or("Nemotron-Labs-Diffusion config.json is not a JSON object")?;
    for key in ["attention_bias", "mlp_bias"] {
        if obj.get(key).and_then(Value::as_bool) == Some(true) {
            return Err(format!(
                "Nemotron-Labs-Diffusion: {key} = true is not supported (the Ministral 3 decoder has no projection biases)"
            ));
        }
    }
    let rope_theta = obj
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(1_000_000.0);
    let mut rope = obj
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .or_else(|| obj.get("rope_scaling").filter(|v| v.is_object()))
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let rope_obj = rope.as_object_mut().expect("rope parameters are an object");
    rope_obj
        .entry("rope_type")
        .or_insert_with(|| Value::from("default"));
    rope_obj
        .entry("rope_theta")
        .or_insert_with(|| Value::from(rope_theta));
    let rope_type = rope_obj
        .get("type")
        .or_else(|| rope_obj.get("rope_type"))
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string();
    if rope_type != "default" && rope_type != "yarn" {
        return Err(format!(
            "Nemotron-Labs-Diffusion: unsupported rope_type {rope_type:?} (expected \"default\" or \"yarn\")"
        ));
    }
    let has_beta = rope_obj
        .get("llama_4_scaling_beta")
        .is_some_and(|v| !v.is_null());
    let has_original_max = rope_obj
        .get("original_max_position_embeddings")
        .is_some_and(|v| !v.is_null());
    if !has_original_max {
        rope_obj.insert(
            "original_max_position_embeddings".to_string(),
            Value::from(4096),
        );
    }
    if !(has_beta && has_original_max) {
        rope_obj.insert("llama_4_scaling_beta".to_string(), Value::from(0.0));
    }
    obj.insert("rope_parameters".to_string(), rope);
    obj.remove("sliding_window");
    obj.remove("layer_types");
    obj.entry("tie_word_embeddings")
        .or_insert(Value::Bool(false));

    let args: ministral3::ModelArgs = serde_json::from_value(cfg.clone()).map_err(|e| {
        format!("Nemotron-Labs-Diffusion: failed to parse config.json as a Ministral 3 config: {e}")
    })?;
    let nld: NldConfig = serde_json::from_value(cfg)
        .map_err(|e| format!("Nemotron-Labs-Diffusion: failed to parse config.json: {e}"))?;
    if nld.dlm_paradigm != "bidirectional" && nld.dlm_paradigm != "autoregressive" {
        return Err(format!(
            "Nemotron-Labs-Diffusion: unsupported dlm_paradigm {:?}",
            nld.dlm_paradigm
        ));
    }
    if nld.mask_token_id < 0 || nld.mask_token_id >= nld.vocab_size as i64 {
        return Err(format!(
            "Nemotron-Labs-Diffusion: mask_token_id {} is out of range for vocab_size {}",
            nld.mask_token_id, nld.vocab_size
        ));
    }
    NldGenerationMode::parse(&nld.default_generation_mode)?;
    Ok((args, nld))
}

/// Rename checkpoint keys to the Ministral 3 layout.
///
/// The NVIDIA checkpoint stores the decoder as `encoder.*` and the head as
/// `diffusion_head.weight`; an mlx-vlm export stores them as
/// `language_model.model.*` and `language_model.diffusion_head.*`. Both map
/// to `model.*` and `lm_head.*`.
pub fn sanitize_weight_keys(weights: WeightMap) -> WeightMap {
    weights
        .into_iter()
        .map(|(key, value)| {
            let key = key.strip_prefix("language_model.").unwrap_or(&key);
            let key = if let Some(rest) = key.strip_prefix("encoder.") {
                format!("model.{rest}")
            } else if let Some(rest) = key.strip_prefix("diffusion_head.") {
                format!("lm_head.{rest}")
            } else {
                key.to_string()
            };
            (key, value)
        })
        .collect()
}

/// A loaded Nemotron-Labs-Diffusion model.
pub struct NemotronLabsDiffusionModel {
    ar: Ministral3Wrapper,
    pub(crate) mask_token_id: i32,
    pub(crate) vocab_size: i32,
    pub(crate) eos_token_ids: Vec<i32>,
    pub(crate) default_mode: NldGenerationMode,
    pub(crate) default_steps: usize,
    pub(crate) default_threshold: Option<f32>,
}

impl NemotronLabsDiffusionModel {
    /// Load from a checkpoint directory.
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<Self, String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let raw: Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        let (args, nld) = normalize_config(&raw)?;
        let weights = sanitize_weight_keys(crate::models::load_text_weights(model_dir, None)?);
        Self::from_weights(&weights, &args, &nld)
    }

    /// Build from Ministral 3 keyed weights (see [`sanitize_weight_keys`]).
    pub fn from_weights(
        weights: &WeightMap,
        args: &ministral3::ModelArgs,
        nld: &NldConfig,
    ) -> Result<Self, String> {
        let model = Ministral3Model::from_weights(weights, args)?;
        let eos_token_ids = nld.eos_token_ids();
        Ok(Self {
            ar: Ministral3Wrapper::new(model).with_eos_token_ids(eos_token_ids.clone()),
            mask_token_id: nld.mask_token_id as i32,
            vocab_size: nld.vocab_size as i32,
            eos_token_ids,
            default_mode: NldGenerationMode::parse(&nld.default_generation_mode)?,
            default_steps: nld.default_diffusion_steps,
            default_threshold: nld.default_diffusion_threshold,
        })
    }

    /// The autoregressive model the engine, scheduler and server drive.
    pub fn language_model(&self) -> &Ministral3Wrapper {
        &self.ar
    }

    /// The checkpoint's `default_generation_mode`.
    pub fn default_generation_mode(&self) -> NldGenerationMode {
        self.default_mode
    }

    /// The checkpoint's `eos_token_id` set.
    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    fn decoder(&self) -> &Ministral3Model {
        self.ar.model()
    }

    /// One fresh dense KV cache per layer for the block-diffusion engine.
    pub(crate) fn make_diffusion_caches(&self) -> Vec<KVCache> {
        (0..self.decoder().layers.len())
            .map(|_| KVCache::new())
            .collect()
    }

    /// Final-normed hidden states `[1, L, hidden]` for `ids` at the cache
    /// offset, appending the block K/V to `caches` and attending causally
    /// (prompt prefill and block commit).
    pub(crate) fn hidden_append(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
    ) -> UniquePtr<MlxArray> {
        self.hidden(ids, BlockCaches::Append(caches))
    }

    /// Final-normed hidden states `[1, L, hidden]` for `ids` attending
    /// bidirectionally over the frozen cache prefix plus `ids`, without
    /// writing the cache (one denoising step).
    pub(crate) fn hidden_readonly(
        &self,
        ids: &MlxArray,
        caches: &[KVCache],
    ) -> UniquePtr<MlxArray> {
        self.hidden(ids, BlockCaches::ReadOnly(caches))
    }

    /// Vocabulary logits for hidden states `[1, R, hidden]`.
    pub(crate) fn project(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        let model = self.decoder();
        match &model.lm_head {
            Some(head) => head.forward(hidden),
            None => model.embed_tokens.as_linear(hidden),
        }
    }

    fn hidden(&self, ids: &MlxArray, mut caches: BlockCaches<'_>) -> UniquePtr<MlxArray> {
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
            h = eager_layer_forward(layer, &h, &attn_scale, offset, &mut caches, index);
        }
        model.norm.forward(&h)
    }
}

/// The caches one block forward reads, and whether it writes them.
enum BlockCaches<'a> {
    Append(&'a mut [KVCache]),
    ReadOnly(&'a [KVCache]),
}

impl BlockCaches<'_> {
    fn offset(&self) -> i32 {
        match self {
            BlockCaches::Append(caches) => caches.first().map_or(0, |c| c.offset),
            BlockCaches::ReadOnly(caches) => caches.first().map_or(0, |c| c.offset),
        }
    }
}

/// One decoder layer with the reference's `transformers_parity` attention
/// (mlx-vlm `_transformers_eager_attention`), which its default `native`
/// diffusion sampler switches on for the whole `generate_blocks` call: the
/// scores are an f32 matmul of the f32 query and key, masked with the f32
/// minimum, softmaxed in f32 and cast back to the activation dtype before
/// the value matmul.
fn eager_layer_forward(
    layer: &TransformerBlock,
    x: &MlxArray,
    attn_scale: &[f32],
    offset: i32,
    caches: &mut BlockCaches<'_>,
    index: usize,
) -> UniquePtr<MlxArray> {
    let attn = &layer.self_attn;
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
    let scale_arr = mlxcel_core::from_slice_f32(attn_scale, &[1, 1, l, 1]);
    let scale_arr = mlxcel_core::astype(&scale_arr, mlxcel_core::array_dtype(&q));
    let q = mlxcel_core::multiply(&q, &scale_arr);

    let causal = matches!(caches, BlockCaches::Append(_));
    let (keys, values) = match caches {
        BlockCaches::Append(c) => c[index].update_and_fetch(k, v),
        BlockCaches::ReadOnly(c) => match c[index].visible_state() {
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
        },
    };

    let out = eager_attention(&q, &keys, &values, attn.scale, causal && l > 1);
    let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
    let out = mlxcel_core::reshape(&out, &[b, l, attn.num_heads * attn.head_dim]);
    let h = mlxcel_core::add(x, &attn.o_proj.forward(&out));
    let normed = layer.post_attention_layernorm.forward(&h);
    mlxcel_core::add(&h, &layer.mlp.forward(&normed))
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

#[cfg(test)]
mod tests;
