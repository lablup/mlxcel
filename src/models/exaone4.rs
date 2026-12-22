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

//! ExaOne 4 model implementation using mlxcel-core
//!
//! Key features:
//! - Sliding window pattern string: "L" for local, "G" for global
//! - Local layers: sliding window mask + RoPE + RotatingKVCache
//! - Global layers: full attention + NO RoPE + standard KVCache
//! - Q/K RMSNorm normalization
//! - Output-norm architecture: h = x + norm(attn_out), out = h + norm(mlp_out)

use mlxcel_core::layers::{KVCache, RMSNorm, RotatingKVCache, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{
    PrefillAttention, SlidingPrefillKeys, prefill_causal_mask, prefill_sliding_window_mask,
};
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
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub head_dim: usize,
    pub tie_word_embeddings: bool,
    /// Absent from a transformers 5 save whose `rope_parameters` names the
    /// default scheme (#2443); an empty map reads as no scaling.
    #[serde(default)]
    pub rope_scaling: std::collections::HashMap<String, serde_json::Value>,

    #[serde(default)]
    pub sliding_window: Option<usize>,

    #[serde(default)]
    pub sliding_window_pattern: Option<String>,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }
}

// Attention.
pub struct Attention {
    pub q_proj: UnifiedLinear,
    pub k_proj: UnifiedLinear,
    pub v_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub is_local: bool,
    pub window_size: i32,
    pub use_rope: bool,
    pub rope_base: f32,
    /// Pre-computed frequencies for llama3/yarn RoPE scaling (None = use base theta)
    pub rope_freqs: Option<UniquePtr<MlxArray>>,
    pub q_norm: RMSNorm,
    pub k_norm: RMSNorm,
}

impl Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut dyn CacheInterface,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Project Q, K, V
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let mut q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let mut k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Apply Q/K normalization BEFORE transpose
        q = self.q_norm.forward(&q);
        k = self.k_norm.forward(&k);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset();

        // Apply RoPE (local layers always, global layers only when no sliding window pattern)
        let (q, k) = if self.use_rope {
            if let Some(ref freqs) = self.rope_freqs {
                // Llama3/Yarn RoPE with precomputed frequencies
                let q_rope =
                    mlxcel_core::fast_rope_with_freqs(&q, self.head_dim, false, 1.0, offset, freqs);
                let k_rope =
                    mlxcel_core::fast_rope_with_freqs(&k, self.head_dim, false, 1.0, offset, freqs);
                (q_rope, k_rope)
            } else {
                let q_rope =
                    mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
                let k_rope =
                    mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);
                (q_rope, k_rope)
            }
        } else {
            (q, k)
        };

        // Update KV cache and get sliced views
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Scaled dot-product attention (handles GQA expansion internally). A
        // mask-less multi-token forward is a single-row prefill whose model
        // left the mask to MLX's causal mode or native window route (#3072).
        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(
                &q,
                &cache_k,
                &cache_v,
                self.scale,
                self.window_size,
            )
        } else if l > 1 {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q,
                    &cache_k,
                    &cache_v,
                    self.scale,
                    mask_ptr,
                    0.0,
                    self.window_size,
                )
            }
        } else {
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, self.window_size)
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        // Project Q, K, V
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);

        // Reshape to [batch, seq_len, n_heads, head_dim]
        let mut q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let mut k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        // Apply Q/K normalization BEFORE transpose
        q = self.q_norm.forward(&q);
        k = self.k_norm.forward(&k);

        // Transpose to [batch, n_heads, seq_len, head_dim]
        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offsets: Vec<i32> = caches.iter().map(|c| c.offset()).collect();

        // Apply RoPE (local layers always, global layers only when no sliding window pattern)
        let (q, k) = if self.use_rope {
            if let Some(ref freqs) = self.rope_freqs {
                // Llama3/Yarn RoPE with precomputed frequencies
                let q_rope = mlxcel_core::fast_rope_batched_with_freqs(
                    &q,
                    self.head_dim,
                    false,
                    1.0,
                    &offsets,
                    freqs,
                );
                let k_rope = mlxcel_core::fast_rope_batched_with_freqs(
                    &k,
                    self.head_dim,
                    false,
                    1.0,
                    &offsets,
                    freqs,
                );
                (q_rope, k_rope)
            } else {
                let q_rope = mlxcel_core::fast_rope_batched(
                    &q,
                    self.head_dim,
                    false,
                    self.rope_base,
                    1.0,
                    &offsets,
                );
                let k_rope = mlxcel_core::fast_rope_batched(
                    &k,
                    self.head_dim,
                    false,
                    self.rope_base,
                    1.0,
                    &offsets,
                );
                (q_rope, k_rope)
            }
        } else {
            (q, k)
        };

        // Update KV cache and get sliced views
        let attn_out = attend_batched_rows(&q, &k, &v, caches, self.scale, None);

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        is_local: Option<bool>,
        rope_freqs: Option<UniquePtr<MlxArray>>,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let q_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), group_size, bits)?;
        let k_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.k_proj", prefix), group_size, bits)?;
        let v_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.v_proj", prefix), group_size, bits)?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let head_dim = args.head_dim as i32;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Load Q/K normalization
        let q_norm_weight = get_weight_copy(weights, &format!("{}.q_norm.weight", prefix))?;
        let k_norm_weight = get_weight_copy(weights, &format!("{}.k_norm.weight", prefix))?;

        let q_norm = RMSNorm::new(q_norm_weight, args.rms_norm_eps);
        let k_norm = RMSNorm::new(k_norm_weight, args.rms_norm_eps);

        // Python: self.use_rope = is_local is None or is_local
        // None (no pattern) → all layers use RoPE
        // Some(true) → local layers use RoPE
        // Some(false) → global layers don't use RoPE
        let use_rope = is_local.unwrap_or(true);

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            scale,
            is_local: is_local.unwrap_or(false),
            window_size: if is_local.unwrap_or(false) {
                args.sliding_window.unwrap_or(512) as i32
            } else {
                0
            },
            use_rope,
            rope_base: args.rope_theta,
            rope_freqs,
            q_norm,
            k_norm,
        })
    }
}

// MLP.
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(result) = mlxcel_core::layers::compiled_swiglu_mlp(
            x,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ) {
            return result;
        }

        // SiLU(gate_proj(x)) * up_proj(x)
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);

        // SiLU activation
        let gate_silu = mlxcel_core::silu(&gate);

        // Element-wise product
        let activated = mlxcel_core::multiply(&gate_silu, &up);

        // Down projection
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate_proj", prefix),
            group_size,
            bits,
        )?;
        let up_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.up_proj", prefix), group_size, bits)?;
        let down_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.down_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

// Transformer Block (Output-norm: norm outputs before residual add).
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub post_attention_layernorm: RMSNorm,
    pub post_feedforward_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut dyn CacheInterface,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Attention: norm output THEN add residual
        // Python: h = x + self.post_attention_layernorm(r)
        let attn_out = self.self_attn.forward(x, cache, mask);
        let attn_normed = self.post_attention_layernorm.forward(&attn_out);
        let h = mlxcel_core::add(x, &attn_normed);

        // MLP: norm output THEN add residual
        // Python: out = h + self.post_feedforward_layernorm(r)
        let mlp_out = self.mlp.forward(&h);
        let mlp_normed = self.post_feedforward_layernorm.forward(&mlp_out);
        mlxcel_core::add(&h, &mlp_normed)
    }

    pub fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut LayerState],
    ) -> UniquePtr<MlxArray> {
        // Attention: norm output THEN add residual
        // Python: h = x + self.post_attention_layernorm(r)
        let attn_out = self.self_attn.forward_batched_decode(x, caches);
        let attn_normed = self.post_attention_layernorm.forward(&attn_out);
        let h = mlxcel_core::add(x, &attn_normed);

        // MLP: norm output THEN add residual
        // Python: out = h + self.post_feedforward_layernorm(r)
        let mlp_out = self.mlp.forward(&h);
        let mlp_normed = self.post_feedforward_layernorm.forward(&mlp_out);
        mlxcel_core::add(&h, &mlp_normed)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        is_local: Option<bool>,
        rope_freqs: Option<UniquePtr<MlxArray>>,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(
            weights,
            args,
            &format!("{}.self_attn", prefix),
            is_local,
            rope_freqs,
        )?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let post_attn_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;
        let post_ff_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_feedforward_layernorm.weight", prefix),
        )?;

        let post_attention_layernorm = RMSNorm::new(post_attn_norm_weight, args.rms_norm_eps);
        let post_feedforward_layernorm = RMSNorm::new(post_ff_norm_weight, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            post_attention_layernorm,
            post_feedforward_layernorm,
        })
    }
}

// Cache Interface (trait for KVCache / RotatingKVCache polymorphism).
pub trait CacheInterface {
    fn offset(&self) -> i32;
    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>);
}

impl CacheInterface for KVCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(k, v)
    }
}

impl CacheInterface for RotatingKVCache {
    fn offset(&self) -> i32 {
        self.offset
    }

    fn update_and_fetch(
        &mut self,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        self.update_and_fetch(k, v)
    }
}

fn layer_state_as_interface(state: &mut LayerState) -> &mut dyn CacheInterface {
    match state {
        LayerState::Kv(c) => c,
        LayerState::Rotating(c) => c,
        other => panic!(
            "EXAONE 4 forward over a {} layer: the layer state does not match layer_state_kinds()",
            other.storage_name()
        ),
    }
}

pub(crate) const EXAONE4_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "exaone4",
    label: "EXAONE 4",
    encoding: LayerStateEncoding::Windowed {
        standard: "standard",
        rotating: "rotating",
    },
};

// ExaOne4 Model.
pub struct ExaOne4Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: Option<UnifiedLinear>,
    pub sliding_window: Option<usize>,
    pub pattern: Option<Vec<char>>,
    /// The window the local layers' `RotatingKVCache`s are built with
    /// (`sliding_window`, default 512), validated at load (issue #2790).
    sliding_cache_window: i32,
}

impl ExaOne4Model {
    fn layer_kinds(&self) -> Vec<LayerStateKind> {
        self.layers
            .iter()
            .map(|layer| {
                if layer.self_attn.is_local {
                    LayerStateKind::sliding(self.sliding_cache_window)
                } else {
                    LayerStateKind::Full
                }
            })
            .collect()
    }

    fn forward_batched_decode_with_state(
        &self,
        input_ids: &MlxArray,
        caches: &mut [&mut [LayerState]],
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for (index, layer) in self.layers.iter().enumerate() {
            let mut rows: Vec<&mut LayerState> =
                caches.iter_mut().map(|row| &mut row[index]).collect();
            h = layer.forward_batched_decode(&h, &mut rows);
        }
        let h = self.norm.forward(&h);
        match &self.lm_head {
            Some(head) => head.forward(&h),
            None => self.embed_tokens.as_linear(&h),
        }
    }

    /// Forward pass through the entire model
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        mask_local: Option<&MlxArray>,
        mask_global: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask_local, mask_global, None)
    }

    /// [`Self::forward`] projecting every position (`row == None`) or only
    /// position `row` (`[B, 1, vocab]`, the prefill's sampled row, #3070).
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        mask_local: Option<&MlxArray>,
        mask_global: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Embed tokens
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers
        for (i, layer) in self.layers.iter().enumerate() {
            let mask = if layer.self_attn.is_local {
                mask_local
            } else {
                mask_global
            };
            h = layer.forward(&h, layer_state_as_interface(&mut caches[i]), mask);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        // Final norm
        let h = self.norm.forward(&h);

        // LM head
        if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    /// Create KV caches for all layers (local = RotatingKVCache, global = KVCache)
    pub fn make_caches(&self) -> Vec<LayerState> {
        self.make_caches_with_modes(None)
    }

    /// [`Self::make_caches`] with every layer stored in its resolved KV cache
    /// mode; `None` keeps all layers FP16.
    pub(crate) fn make_caches_with_modes(
        &self,
        modes: Option<&KvCacheLayerModes>,
    ) -> Vec<LayerState> {
        match modes {
            Some(modes) => modes.build_layer_state(&self.layer_kinds()),
            None => self
                .layer_kinds()
                .into_iter()
                .map(|kind| LayerState::new(&kind, KVCacheMode::Fp16))
                .collect(),
        }
    }

    /// Load model from directory
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Load weights
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Load quantized embedding
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Parse sliding window pattern
        let pattern = args
            .sliding_window_pattern
            .as_ref()
            .map(|s| s.chars().collect::<Vec<_>>());

        // Compute RoPE frequencies (llama3 scaling if configured)
        let rope_freqs = compute_rope_freqs(args);

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            // Python: is_local = pattern[i % len(pattern)] == "L" if pattern else None
            let is_local = pattern.as_ref().map(|pat| pat[i % pat.len()] == 'L');

            // Clone rope_freqs for layers that use RoPE
            let use_rope = is_local.unwrap_or(true);
            let layer_freqs = if use_rope {
                rope_freqs.as_ref().map(|f| mlxcel_core::copy(f))
            } else {
                None
            };

            let layer = TransformerBlock::from_weights(weights, args, i, is_local, layer_freqs)?;
            layers.push(layer);
        }

        let sliding_cache_window = crate::models::model_owned::cache_window(
            "ExaOne 4",
            args.sliding_window.unwrap_or(512),
            layers.iter().any(|layer| layer.self_attn.is_local),
        )?;

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head (or use tied embeddings)
        let lm_head = if args.tie_word_embeddings {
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
            sliding_window: args.sliding_window,
            pattern: pattern.clone(),
            sliding_cache_window,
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

/// Compute llama3 RoPE frequencies from rope_scaling config.
/// Returns None for default RoPE (no scaling or unsupported type).
fn compute_rope_freqs(args: &ModelArgs) -> Option<UniquePtr<MlxArray>> {
    let scaling = &args.rope_scaling;
    let rope_type = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("default");

    if rope_type != "llama3" {
        return None;
    }

    let factor = scaling
        .get("factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let low_freq_factor = scaling
        .get("low_freq_factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let high_freq_factor = scaling
        .get("high_freq_factor")
        .and_then(|v| v.as_f64())
        .unwrap_or(4.0) as f32;
    let old_context_len = scaling
        .get("original_max_position_embeddings")
        .and_then(|v| v.as_f64())
        .unwrap_or(8192.0) as f32;

    let dims = args.head_dim;
    let base = args.rope_theta;

    let low_freq_wavelen = old_context_len / low_freq_factor;
    let high_freq_wavelen = old_context_len / high_freq_factor;

    // Compute freqs = base^(arange(0, dims, 2) / dims)
    let half_dims = dims / 2;
    let mut freq_vals = Vec::with_capacity(half_dims);
    for i in 0..half_dims {
        let exp = (2 * i) as f32 / dims as f32;
        let freq = base.powf(exp);
        let wavelen = 2.0 * std::f32::consts::PI * freq;

        let adjusted = if wavelen > low_freq_wavelen {
            // Low frequency: scale by factor
            freq * factor
        } else if wavelen > high_freq_wavelen {
            // Medium frequency: smooth interpolation
            let smooth = (old_context_len / wavelen - low_freq_factor)
                / (high_freq_factor - low_freq_factor);
            freq / ((1.0 - smooth) / factor + smooth)
        } else {
            // High frequency: no change
            freq
        };
        freq_vals.push(adjusted);
    }

    Some(mlxcel_core::from_slice_f32(&freq_vals, &[half_dims as i32]))
}

// LanguageModel trait implementation.
use crate::models::model_owned::{
    KvCacheLayerModes, forward_scheduler_owned_anonymous_batch, refuse_scheduler_owned_sequence_id,
    trim_fallback_layer_state, validate_layer_state_forward,
};
use mlxcel_core::cache::{
    KVCacheMode, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, SequenceId, attend_batched_rows,
};
use mlxcel_core::generate::BatchedDecodeKind;
use std::cell::RefCell;

impl ExaOne4Model {
    pub fn forward_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(input_ids, caches, None)
    }

    /// [`Self::forward_with_caches`] for every position or for `row` alone.
    fn forward_rows_with_caches(
        &self,
        input_ids: &MlxArray,
        caches: &mut [LayerState],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(input_ids);
        let seq_len = shape[1];

        // Get offsets for mask creation
        let local_idx = self
            .layers
            .iter()
            .position(|l| l.self_attn.is_local)
            .unwrap_or(0);
        let global_idx = self
            .layers
            .iter()
            .position(|l| !l.self_attn.is_local)
            .unwrap_or(0);

        let local_offset = caches[local_idx].offset();
        let global_offset = caches[global_idx].offset();

        // Create masks (cast to bfloat16 to match model weights dtype for
        // SDPA). Each is `None` for a decode row and where a single row can
        // take MLX's causal mode or native window route instead and MLX fuses
        // it (#3072); the attention layer runs `maskless_prefill_attention`.
        let attn = &self.layers[global_idx].self_attn;
        let attention = PrefillAttention::new(
            attn.num_heads as usize,
            attn.num_kv_heads as usize,
            attn.head_dim as usize,
        );
        let dtype = mlxcel_core::array_dtype(&self.norm.weight);
        let batch = shape[0];
        let to_bf16 =
            |mask: UniquePtr<MlxArray>| mlxcel_core::astype(&mask, mlxcel_core::dtype::BFLOAT16);
        let mask_local = self.sliding_window.and_then(|w| {
            // Full-width windowed mask for a fresh single-pass prefill that
            // exceeds the window (RotatingKVCache keeps all prefill keys),
            // clamped mask otherwise. See issue #408.
            prefill_sliding_window_mask(
                seq_len,
                local_offset,
                w as i32,
                batch,
                attention,
                dtype,
                SlidingPrefillKeys::Rotating,
            )
            .map(to_bf16)
        });

        let mask_global =
            prefill_causal_mask(seq_len, global_offset, batch, attention, dtype).map(to_bf16);

        self.forward_rows(
            input_ids,
            caches,
            mask_local.as_ref().map(|m| m.as_ref().unwrap()),
            mask_global.as_ref().map(|m| m.as_ref().unwrap()),
            row,
        )
    }
}

/// Wrapper for ExaOne4Model that implements LanguageModel trait.
/// Per-sequence sliding/full cache state is scheduler-owned (ADR 0010, #3325).
pub struct ExaOne4Wrapper {
    model: ExaOne4Model,
    fallback: RefCell<Vec<LayerState>>,
    kv_cache_layer_modes: KvCacheLayerModes,
}

impl ExaOne4Wrapper {
    pub fn new(model: ExaOne4Model) -> Self {
        let fallback = RefCell::new(model.make_caches());
        Self {
            model,
            fallback,
            kv_cache_layer_modes: KvCacheLayerModes::new(),
        }
    }

    fn fresh_state(&self) -> Vec<LayerState> {
        self.model
            .make_caches_with_modes(Some(&self.kv_cache_layer_modes))
    }

    pub fn reset_caches(&self) {
        *self.fallback.borrow_mut() = self.fresh_state();
    }
}

impl mlxcel_core::generate::LanguageModel for ExaOne4Wrapper {
    fn forward(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [mlxcel_core::layers::KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
    }

    fn make_caches(&self) -> Vec<mlxcel_core::layers::KVCache> {
        self.reset_caches();
        Vec::new()
    }

    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(self.model.layer_kinds())
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(self.fresh_state())
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(EXAONE4_LAYER_STATE_SNAPSHOT)
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape =
            validate_layer_state_forward("EXAONE 4", self.model.layers.len(), request, rows)?;
        if let [state] = rows {
            return Ok(self.model.forward_rows_with_caches(
                request.input_ids,
                state,
                request.last_pos,
            ));
        }
        if shape[1] != 1 || request.mask.is_some() {
            if request.input_embeddings.is_some() || request.last_pos.is_some() {
                return Err(
                    "EXAONE 4 forward: a multi-row batch takes token ids and returns every position"
                        .to_string(),
                );
            }
            let mut result: Option<UniquePtr<MlxArray>> = None;
            for (row_idx, state) in rows.iter_mut().enumerate() {
                let input = mlxcel_core::slice(
                    request.input_ids,
                    &[row_idx as i32, 0],
                    &[row_idx as i32 + 1, shape[1]],
                );
                let logits = self.model.forward_with_caches(&input, state);
                result = Some(match result {
                    Some(acc) => mlxcel_core::concatenate(&acc, &logits, 0),
                    None => logits,
                });
            }
            return result.ok_or_else(|| "EXAONE 4 forward: empty batch".to_string());
        }
        Ok(self
            .model
            .forward_batched_decode_with_state(request.input_ids, rows))
    }

    fn set_kv_cache_layer_modes(&self, modes: Vec<KVCacheMode>) {
        self.kv_cache_layer_modes.set(modes);
        self.reset_caches();
    }

    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        self.kv_cache_layer_modes.clone_modes()
    }

    /// Sliding layers hold a `RotatingKVCache`, which stores FP16 for every
    /// mode but an aligned `Turbo4Asym` (issue #2783).
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        let window = self.model.sliding_cache_window;
        self.kv_cache_layer_modes.storage_modes(|layer_idx| {
            self.model
                .layers
                .get(layer_idx)
                .is_some_and(|layer| layer.self_attn.is_local)
                .then_some(window)
                .map_or(LayerStateKind::Full, LayerStateKind::sliding)
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        self.kv_cache_layer_modes
            .supports_padded_prefill(&self.model.layer_kinds())
    }

    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        trim_fallback_layer_state("EXAONE 4", &self.fallback, seq, excess)
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        self.reset_caches();
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("EXAONE 4", seq_id);
        }
        let mut state = self.fallback.borrow_mut();
        self.model.forward_with_caches(input_ids, &mut state)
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
        if let Some(seq_id) = seq_id {
            refuse_scheduler_owned_sequence_id("EXAONE 4", seq_id);
        }
        // No embeddings path: decline so the default keeps its behavior.
        if input_embeddings.is_some() {
            return None;
        }
        let mut state = self.fallback.borrow_mut();
        Some(
            self.model
                .forward_rows_with_caches(input_ids, &mut state, Some(last_pos)),
        )
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        forward_scheduler_owned_anonymous_batch(self, "EXAONE 4", input_ids, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(&seq_id) = seq_ids.and_then(|ids| ids.first()) {
            refuse_scheduler_owned_sequence_id("EXAONE 4", seq_id);
        }
        self.forward_batched(input_ids, batch_caches, mask)
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // `[|endofturn|]`, from the shared stop table (#4194).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("exaone4")
    }
}
