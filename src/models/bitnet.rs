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

//! BitNet b1.58 (ternary-weight) model.
//!
//! Llama-style transformer where every projection is a `BitLinear`: 1.58-bit
//! ternary weights ({-1, 0, +1}) packed 4-per-uint8, multiplied directly on the
//! packed bytes by a custom Metal kernel (`bitlinear_matmul`) scaled by a single
//! `weight_scale`. Two extra differences from Llama: an `attn_sub_norm` before
//! `o_proj`, an `ffn_sub_norm` inside the MLP, and a squared-ReLU MLP
//! (`relu2(gate) * up`). Embedding and (untied) lm_head stay full precision.
//!
//! Reference:
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/bitnet.py
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/bitlinear_layers.py

use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

/// Refuse a BitNet checkpoint on a backend with no `bitlinear_matmul` port.
///
/// Every other fused kernel in mlxcel has an MLX graph fallback; this one does
/// not, so before issue #1803 the launcher reached `fast::cuda_kernel` on any
/// non-Metal backend and its throw crossed the cxx bridge into a `noexcept`
/// extern, ending the process. That was never ROCm-only: a CPU-only build took
/// the same path. Metal, CUDA and ROCm all have ports now (issue #1862), so
/// this refuses only where no kernel exists at all, or where the ROCm port is
/// held back on a wave64 device (issue #2147), and it refuses at load rather
/// than mid-request.
fn reject_without_bitlinear_kernel() -> Result<(), String> {
    if mlxcel_core::bitlinear_kernel_available() {
        return Ok(());
    }
    Err(
        "BitNet checkpoints need the bitlinear_matmul kernel, which has Metal, CUDA and ROCm ports \
         (the ROCm port is validated on 32-lane wavefronts only). This build has no GPU backend, or \
         the ROCm device's wavefront is not 32 lanes, and the op has no graph fallback, so the model \
         cannot run here."
            .to_string(),
    )
}

// Config.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct BitNetConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub rope_traditional: bool,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub eos_token_id: Option<i32>,
    #[serde(default)]
    pub quantization_config: Option<BitNetQuantConfig>,
}

mlxcel_core::impl_rope_lifting_deserialize!(BitNetConfig);

#[derive(Debug, Clone, Deserialize)]
pub struct BitNetQuantConfig {
    #[serde(default)]
    pub linear_class: Option<String>,
}

fn default_rope_theta() -> f32 {
    10000.0
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_true() -> bool {
    true
}

impl BitNetConfig {
    pub fn head_dim(&self) -> i32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads) as i32
    }

    /// Scales are inverted unless the checkpoint uses the `autobitlinear`
    /// linear class (mlx-lm `bitnet_quantize`).
    pub fn invert_weight_scales(&self) -> bool {
        self.quantization_config
            .as_ref()
            .and_then(|q| q.linear_class.as_deref())
            != Some("autobitlinear")
    }
}

// BitLinear: ternary-weight linear with a single output scale.
pub struct BitLinear {
    packed_weight: UniquePtr<MlxArray>, // [out/4, in] uint8
    weight_scale: UniquePtr<MlxArray>,  // [1]
    bias: Option<UniquePtr<MlxArray>>,
    in_features: i32,
    out_features: i32,
    invert_weight_scales: bool,
}

impl BitLinear {
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        in_features: i32,
        out_features: i32,
        invert_weight_scales: bool,
    ) -> Result<Self, String> {
        let packed_weight = get_weight_copy(weights, &format!("{}.weight", prefix))?;
        let weight_scale = get_weight_copy(weights, &format!("{}.weight_scale", prefix))?;
        let bias = weights
            .get(&format!("{}.bias", prefix))
            .map(|w| mlxcel_core::copy(w));
        Ok(Self {
            packed_weight,
            weight_scale,
            bias,
            in_features,
            out_features,
            invert_weight_scales,
        })
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let y = mlxcel_core::bitlinear_matmul(
            x,
            &self.packed_weight,
            &self.weight_scale,
            self.in_features,
            self.out_features,
            self.invert_weight_scales,
        )
        // `reject_without_bitlinear_kernel` refuses the checkpoint at load on a
        // backend with no port, so reaching here means one exists. A panic
        // unwinds and fails the request; the pre-#1803 behaviour was a C++
        // throw across a `noexcept` extern, which ended the process.
        .expect("bitlinear_matmul: no kernel port, which load should have refused");
        match &self.bias {
            Some(b) => mlxcel_core::add(&y, b),
            None => y,
        }
    }
}

// Attention.
pub struct BitNetAttention {
    q_proj: BitLinear,
    k_proj: BitLinear,
    v_proj: BitLinear,
    o_proj: BitLinear,
    attn_sub_norm: RMSNorm,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_base: f32,
    rope_traditional: bool,
}

impl BitNetAttention {
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &BitNetConfig,
    ) -> Result<Self, String> {
        let hidden = cfg.hidden_size as i32;
        let n_heads = cfg.num_attention_heads as i32;
        let n_kv_heads = cfg.num_key_value_heads as i32;
        let head_dim = cfg.head_dim();
        let invert = cfg.invert_weight_scales();

        let q_proj = BitLinear::from_weights(
            weights,
            &format!("{}.q_proj", prefix),
            hidden,
            n_heads * head_dim,
            invert,
        )?;
        let k_proj = BitLinear::from_weights(
            weights,
            &format!("{}.k_proj", prefix),
            hidden,
            n_kv_heads * head_dim,
            invert,
        )?;
        let v_proj = BitLinear::from_weights(
            weights,
            &format!("{}.v_proj", prefix),
            hidden,
            n_kv_heads * head_dim,
            invert,
        )?;
        let o_proj = BitLinear::from_weights(
            weights,
            &format!("{}.o_proj", prefix),
            n_heads * head_dim,
            hidden,
            invert,
        )?;
        let attn_sub_norm = RMSNorm::new(
            get_weight_copy(weights, &format!("{}.attn_sub_norm.weight", prefix))?,
            cfg.rms_norm_eps,
        );

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            attn_sub_norm,
            n_heads,
            n_kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            rope_base: cfg.rope_theta,
            rope_traditional: cfg.rope_traditional,
        })
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.n_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.n_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.n_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        let q = mlxcel_core::fast_rope(
            &q,
            self.head_dim,
            self.rope_traditional,
            self.rope_base,
            1.0,
            offset,
        );
        let k = mlxcel_core::fast_rope(
            &k,
            self.head_dim,
            self.rope_traditional,
            self.rope_base,
            1.0,
            offset,
        );

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.n_heads * self.head_dim]);

        // BitNet: sub-norm on the attention output before o_proj.
        let attn_out = self.attn_sub_norm.forward(&attn_out);
        self.o_proj.forward(&attn_out)
    }
}

impl SplitAttention for BitNetAttention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.n_heads,
            num_kv_heads: self.n_kv_heads,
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
            mlxcel_core::fast_rope_batched(
                q,
                self.head_dim,
                self.rope_traditional,
                self.rope_base,
                1.0,
                offsets,
            ),
            mlxcel_core::fast_rope_batched(
                k,
                self.head_dim,
                self.rope_traditional,
                self.rope_base,
                1.0,
                offsets,
            ),
        )
    }
}

// MLP: relu2(gate) * up, sub-norm, then down.
pub struct BitNetMLP {
    gate_proj: BitLinear,
    up_proj: BitLinear,
    down_proj: BitLinear,
    ffn_sub_norm: RMSNorm,
}

impl BitNetMLP {
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &BitNetConfig,
    ) -> Result<Self, String> {
        let hidden = cfg.hidden_size as i32;
        let inter = cfg.intermediate_size as i32;
        let invert = cfg.invert_weight_scales();

        Ok(Self {
            gate_proj: BitLinear::from_weights(
                weights,
                &format!("{}.gate_proj", prefix),
                hidden,
                inter,
                invert,
            )?,
            up_proj: BitLinear::from_weights(
                weights,
                &format!("{}.up_proj", prefix),
                hidden,
                inter,
                invert,
            )?,
            down_proj: BitLinear::from_weights(
                weights,
                &format!("{}.down_proj", prefix),
                inter,
                hidden,
                invert,
            )?,
            ffn_sub_norm: RMSNorm::new(
                get_weight_copy(weights, &format!("{}.ffn_sub_norm.weight", prefix))?,
                cfg.rms_norm_eps,
            ),
        })
    }

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::multiply(&mlxcel_core::compiled_relu_squared(&gate), &up);
        let normed = self.ffn_sub_norm.forward(&activated);
        self.down_proj.forward(&normed)
    }
}

// Decoder layer.
pub struct BitNetDecoderLayer {
    self_attn: BitNetAttention,
    mlp: BitNetMLP,
    input_layernorm: RMSNorm,
    post_attention_layernorm: RMSNorm,
}

impl BitNetDecoderLayer {
    pub fn from_weights(
        weights: &WeightMap,
        prefix: &str,
        cfg: &BitNetConfig,
    ) -> Result<Self, String> {
        Ok(Self {
            self_attn: BitNetAttention::from_weights(
                weights,
                &format!("{}.self_attn", prefix),
                cfg,
            )?,
            mlp: BitNetMLP::from_weights(weights, &format!("{}.mlp", prefix), cfg)?,
            input_layernorm: RMSNorm::new(
                get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?,
                cfg.rms_norm_eps,
            ),
            post_attention_layernorm: RMSNorm::new(
                get_weight_copy(
                    weights,
                    &format!("{}.post_attention_layernorm.weight", prefix),
                )?,
                cfg.rms_norm_eps,
            ),
        })
    }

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
            caches, seq_len, 0, "BitNet", layer_idx,
        );
        let attn = forward_split_attention(&self.self_attn, &q, &k, &v, caches, &metadata, mask);
        let attn = self
            .self_attn
            .o_proj
            .forward(&self.self_attn.attn_sub_norm.forward(&attn));
        let h = mlxcel_core::add(x, &attn);
        mlxcel_core::add(
            &h,
            &self.mlp.forward(&self.post_attention_layernorm.forward(&h)),
        )
    }
}

// Model.
pub struct BitNetModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<BitNetDecoderLayer>,
    norm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    eos_token_ids: Vec<i32>,
}

impl BitNetModel {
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
        match &self.lm_head {
            Some(lm_head) => lm_head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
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
            let mut caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "BitNet",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut caches, layer_idx, mask);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, BitNetConfig), String> {
        reject_without_bitlinear_kernel()?;
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config: BitNetConfig = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &config)?;
        Ok((model, config))
    }

    pub fn from_weights(weights: &WeightMap, config: &BitNetConfig) -> Result<Self, String> {
        reject_without_bitlinear_kernel()?;
        // Embedding / lm_head are full precision (not BitLinear); group_size/bits
        // only matter for the affine-quantized -4/6/8bit variants.
        let embed_tokens = UnifiedEmbedding::from_weights(weights, "model.embed_tokens", 64, 4)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(BitNetDecoderLayer::from_weights(
                weights,
                &format!("model.layers.{}", i),
                config,
            )?);
        }

        let norm = RMSNorm::new(
            get_weight_copy(weights, "model.norm.weight")?,
            config.rms_norm_eps,
        );

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(weights, "lm_head", 64, 4)?)
        };

        let eos_token_ids = config.eos_token_id.map(|e| vec![e]).unwrap_or_default();

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids,
        })
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

impl LanguageModel for BitNetModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        BitNetModel::forward(self, input_ids, caches, mask)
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

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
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

    fn make_caches(&self) -> Vec<KVCache> {
        BitNetModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_safe_route_model() -> BitNetModel {
        let mut weights = WeightMap::new();
        let embedding: Vec<f32> = (0..32 * 8).map(|i| -0.1 + (i % 17) as f32 * 0.01).collect();
        weights.insert(
            "model.embed_tokens.weight".into(),
            mlxcel_core::from_slice_f32(&embedding, &[32, 8]),
        );
        BitNetModel {
            embed_tokens: UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", 64, 4)
                .unwrap(),
            layers: Vec::new(),
            norm: RMSNorm::new(
                mlxcel_core::from_slice_f32(&[0.8, 0.9, 1.0, 1.1, 0.7, 1.2, 0.6, 1.3], &[8]),
                1e-5,
            ),
            lm_head: None,
            eos_token_ids: vec![2],
        }
    }

    crate::models::last_row_logits_harness::last_row_case!(
        bitnet_last_row_logits,
        cpu_safe_route_model
    );

    #[test]
    fn native_batch_route_has_exact_b1_and_empty_contract_without_gpu_kernel() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let model = cpu_safe_route_model();
        let prompts: &[&[i32]] = &[&[1], &[2, 3], &[4, 5, 6]];
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
            &model,
            prompts,
            &[7, 8, 9],
            1e-4,
        );
        crate::models::batched_decode_harness::assert_single_row_batch_is_single_sequence_forward(
            &model,
            &[1, 2],
            3,
        );
        crate::models::batched_decode_harness::assert_empty_batch_returns_empty_logits(&model);
        assert_eq!(model.batched_decode_kind(), BatchedDecodeKind::Native);
    }

    #[test]
    fn cpu_build_explicitly_rejects_full_bitlinear_runtime_when_kernel_is_absent() {
        if !mlxcel_core::bitlinear_kernel_available() {
            let err =
                reject_without_bitlinear_kernel().expect_err("CPU build has no BitLinear port");
            assert!(err.contains("no graph fallback"));
        }
    }

    #[cfg(any(feature = "metal", feature = "cuda", feature = "rocm"))]
    #[test]
    fn full_native_batched_decode_runs_when_the_ternary_kernel_is_available() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        if !mlxcel_core::bitlinear_kernel_available() {
            return;
        }
        let config: BitNetConfig = serde_json::from_str(
            r#"{"model_type":"bitnet","hidden_size":8,"num_hidden_layers":1,"intermediate_size":8,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":32,"tie_word_embeddings":true,"quantization_config":{"linear_class":"autobitlinear"}}"#,
        )
        .unwrap();
        let mut weights = WeightMap::new();
        let dense: Vec<f32> = (0..32 * 8).map(|i| -0.1 + (i % 19) as f32 * 0.01).collect();
        weights.insert(
            "model.embed_tokens.weight".into(),
            mlxcel_core::from_slice_f32(&dense, &[32, 8]),
        );
        let packed: Vec<u8> = (0..16).map(|i| (i * 37 + 19) as u8).collect();
        for prefix in [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
        ] {
            weights.insert(
                format!("{prefix}.weight"),
                mlxcel_core::from_bytes(&packed, &[2, 8], mlxcel_core::dtype::UINT8),
            );
            weights.insert(
                format!("{prefix}.weight_scale"),
                mlxcel_core::from_slice_f32(&[0.02], &[1]),
            );
        }
        for key in [
            "model.layers.0.self_attn.attn_sub_norm.weight",
            "model.layers.0.mlp.ffn_sub_norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
        ] {
            weights.insert(
                key.into(),
                mlxcel_core::from_slice_f32(&[0.8, 0.9, 1.0, 1.1, 0.7, 1.2, 0.6, 1.3], &[8]),
            );
        }
        let model = BitNetModel::from_weights(&weights, &config).unwrap();
        let prompts: &[&[i32]] = &[&[1], &[2, 3], &[4, 5, 6]];
        crate::models::batched_decode_harness::assert_batched_decode_matches_sequential(
            &model,
            prompts,
            &[7, 8, 9],
            1e-4,
        );
    }
    /// Known ternary case for the packed BitLinear matmul.
    ///
    /// W (out=4, in=4), packed 4 output rows per uint8 column (value = bits - 1):
    ///   row0 = [ 1,  0, -1,  0]
    ///   row1 = [ 0,  1,  0, -1]
    ///   row2 = [-1, -1,  1,  1]
    ///   row3 = [ 1,  1,  0,  0]
    /// packed[0, col] bits {row0,row1,row2,row3} -> bytes [134, 137, 100, 97].
    /// x = [1, 2, 3, 4], scale = 2.0 (not inverted) =>
    ///   y = (x @ W^T) * 2 = [-4, -4, 8, 6].
    /// Exercises the cross-lane reduction, which the known-case test above does
    /// not reach.
    ///
    /// The kernel walks `in_features` with lane `L` starting at `L * 4` and
    /// striding by `32 * 4 = 128`, then folds the 32 lanes with `simd_sum` on
    /// Metal and `__shfl_down` on CUDA and ROCm. At `in_features = 4` only lane
    /// 0 ever enters that loop, so the fold adds one real value to 31 zeros and
    /// a wrong fold width produces the right answer anyway. 256 gives every lane
    /// two iterations, so the width, the stride and the 2-bit unpacking all have
    /// to be right at once.
    ///
    /// The reference is computed here rather than written down: a hand-computed
    /// expectation over 256 inputs is easier to get wrong than the kernel, and a
    /// wrong expectation that passes is worse than no test.
    #[test]
    fn bitlinear_matmul_folds_every_lane() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        if !mlxcel_core::bitlinear_kernel_available() {
            eprintln!(
                "skipped bitlinear_matmul_folds_every_lane: this backend has no BitLinear kernel port"
            );
            return;
        }
        const IN: usize = 256;
        const OUT: usize = 8;
        const ROWS: usize = OUT / 4;
        const BATCH: usize = 2;
        let scale_value = 0.5f32;

        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };

        let xs: Vec<f32> = (0..BATCH * IN).map(|_| (next() % 9) as f32 - 4.0).collect();
        let packed: Vec<u8> = (0..ROWS * IN).map(|_| (next() % 256) as u8).collect();

        // out[b][row + q * ROWS] = scale * sum_k x[b][k] * (((packed[row][k] >> 2q) & 3) - 1)
        let mut expected = vec![0.0f32; BATCH * OUT];
        for b in 0..BATCH {
            for row in 0..ROWS {
                for q in 0..4 {
                    let mut acc = 0.0f32;
                    for k in 0..IN {
                        let w = packed[row * IN + k];
                        let t = ((w >> (2 * q)) & 3) as f32 - 1.0;
                        acc += xs[b * IN + k] * t;
                    }
                    expected[b * OUT + row + q * ROWS] = acc * scale_value;
                }
            }
        }

        let x = mlxcel_core::from_slice_f32(&xs, &[BATCH as i32, IN as i32]);
        let packed_arr = mlxcel_core::from_bytes(
            &packed,
            &[ROWS as i32, IN as i32],
            mlxcel_core::dtype::UINT8,
        );
        let scale = mlxcel_core::from_slice_f32(&[scale_value], &[1]);
        let y =
            mlxcel_core::bitlinear_matmul(&x, &packed_arr, &scale, IN as i32, OUT as i32, false)
                .expect("bitlinear_matmul");
        let want = mlxcel_core::from_slice_f32(&expected, &[BATCH as i32, OUT as i32]);
        let diff = mlxcel_core::abs(&mlxcel_core::subtract(&y, &want));
        let max_abs = mlxcel_core::item_f32(&mlxcel_core::max_axis(
            &mlxcel_core::reshape(&diff, &[-1]),
            -1,
            false,
        ));
        assert!(
            max_abs < 1e-3,
            "bitlinear_matmul disagrees with the host reference by {max_abs}; \
             a fold narrower than 32 lanes shows up here and not in the 4-input case"
        );
    }

    /// The row-group index has to stay on a grid axis that CUDA does not cap
    /// at 65535. Before the axis swap, one block per (batch, out/4) group put
    /// `batch * out/4` on grid.y, so a 48-token prefill of BitNet-2B
    /// (48 * 1728 = 82944) failed with `cuLaunchKernelEx ... invalid argument`
    /// while a 32-token prefill (55296) passed (GB10, 2026-11-03). The shape
    /// here crosses the limit with tiny tensors so the test is cheap: 40000
    /// rows x 2 groups = 80000 blocks.
    #[test]
    fn bitlinear_matmul_launches_beyond_the_cuda_grid_y_limit() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        if !mlxcel_core::bitlinear_kernel_available() {
            eprintln!(
                "skipped bitlinear_matmul_launches_beyond_the_cuda_grid_y_limit: \
                 this backend has no BitLinear kernel port"
            );
            return;
        }
        const IN: usize = 8;
        const OUT: usize = 8;
        const ROWS: usize = OUT / 4;
        const BATCH: usize = 40_000;
        const SCALE: f32 = 1.0;

        // x all ones, packed byte 0b00011011: the four 2-bit weights are
        // +2, +1, 0, -1 over eight inputs, so each output row is
        // [16, 16, 8, 8, 0, 0, -8, -8].
        let xs = vec![1.0f32; BATCH * IN];
        let packed = vec![0b0001_1011u8; ROWS * IN];
        let mut expected = vec![0.0f32; BATCH * OUT];
        for b in 0..BATCH {
            expected[b * OUT..(b + 1) * OUT]
                .copy_from_slice(&[16.0, 16.0, 8.0, 8.0, 0.0, 0.0, -8.0, -8.0]);
        }

        let x = mlxcel_core::from_slice_f32(&xs, &[BATCH as i32, IN as i32]);
        let packed_arr = mlxcel_core::from_bytes(
            &packed,
            &[ROWS as i32, IN as i32],
            mlxcel_core::dtype::UINT8,
        );
        let scale = mlxcel_core::from_slice_f32(&[SCALE], &[1]);
        let y =
            mlxcel_core::bitlinear_matmul(&x, &packed_arr, &scale, IN as i32, OUT as i32, false)
                .expect("bitlinear_matmul must launch every block group");
        let want = mlxcel_core::from_slice_f32(&expected, &[BATCH as i32, OUT as i32]);
        let diff = mlxcel_core::abs(&mlxcel_core::subtract(&y, &want));
        let max_abs = mlxcel_core::item_f32(&mlxcel_core::max_axis(
            &mlxcel_core::reshape(&diff, &[-1]),
            -1,
            false,
        ));
        assert!(
            max_abs < 1e-3,
            "bitlinear_matmul disagrees with the host reference by {max_abs} at {BATCH} rows; \
             an axis swap that loses the row group shows up here"
        );
    }

    #[test]
    fn bitlinear_matmul_known_ternary_case() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let x = mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
        let packed =
            mlxcel_core::from_bytes(&[134u8, 137, 100, 97], &[1, 4], mlxcel_core::dtype::UINT8);
        let scale = mlxcel_core::from_slice_f32(&[2.0], &[1]);
        if !mlxcel_core::bitlinear_kernel_available() {
            // No BitLinear port on this backend, so there is nothing to check.
            // Printed rather than silent: a gate run that skips this should say
            // so, not look like it passed (issue #1803).
            eprintln!(
                "skipped bitlinear_matmul_known_ternary_case: this backend has no BitLinear kernel port"
            );
            return;
        }
        let y = mlxcel_core::bitlinear_matmul(&x, &packed, &scale, 4, 4, false)
            .expect("bitlinear_matmul");
        let expected = mlxcel_core::from_slice_f32(&[-4.0, -4.0, 8.0, 6.0], &[1, 4]);
        let diff = mlxcel_core::abs(&mlxcel_core::subtract(&y, &expected));
        let max_abs = mlxcel_core::item_f32(&mlxcel_core::max_axis(
            &mlxcel_core::reshape(&diff, &[-1]),
            -1,
            false,
        ));
        assert!(
            max_abs < 1e-4,
            "BitLinear output mismatch, max_abs = {max_abs}"
        );
    }
}
