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

//! ByteDance Seed-OSS (`seed_oss`) dense model implementation using mlxcel-core.
//!
//! Seed-OSS is a plain Llama-style decoder (mirrored from
//! https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/seed_oss.py)
//! with standard residuals and no scalar multipliers. The block is
//! `h = x + self_attn(input_layernorm(x))` then
//! `out = h + mlp(post_attention_layernorm(h))`, followed by a final
//! `model.norm`. The MLP is a standard SwiGLU (`gate_proj`/`up_proj`/`down_proj`).
//!
//! Deltas from a vanilla Llama:
//! - **Split attention bias.** `attention_bias` (true) adds a bias to
//!   `q_proj`/`k_proj`/`v_proj`; `attention_out_bias` (false) controls the
//!   `o_proj` bias separately. `UnifiedLinear::from_weights` loads a `.bias`
//!   only when the checkpoint carries one, so each projection picks up the
//!   correct bias without threading the flags through.
//! - **Explicit `head_dim`.** `head_dim` (128) is read from the config and is
//!   not `hidden_size / num_attention_heads` (5120 / 80 = 64).
//! - **`rope_scaling = {"rope_type": "default"}`.** "default" means no scaling,
//!   so RoPE is a plain `fast_rope` with `rope_theta` (1e7), like granite and
//!   minicpm. No llama3 or linear scaling is applied.
//! - **Untied embeddings.** `tie_word_embeddings` is false, so a separate
//!   `lm_head` (no bias) projects the final hidden state. The tied case reuses
//!   `embed_tokens.as_linear`.

use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::pipeline_hint;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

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

    /// Explicit for Seed-OSS (128); falls back to `hidden / heads` when absent.
    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    /// `{"rope_type": "default"}` for Seed-OSS, which means no scaling. Parsed
    /// for completeness; the forward path always uses plain `fast_rope`.
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,

    /// Bias on q/k/v projections (true for Seed-OSS).
    #[serde(default)]
    pub attention_bias: bool,

    /// Bias on the o_proj output projection, controlled separately from
    /// `attention_bias` (false for Seed-OSS).
    #[serde(default)]
    pub attention_out_bias: bool,

    #[serde(default)]
    pub mlp_bias: bool,

    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_tie_word_embeddings() -> bool {
    true
}

impl ModelArgs {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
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
}

// Decode profiling (env-gated, default-off).
//
// Mirrors the lightweight hooks in `src/models/nemotron_h.rs` and
// `src/models/qwen3_moe.rs` for the dense seed_oss path. Both flags are read
// once from the environment and cached, so the steady-state decode path pays
// only an atomic load per token when profiling is disabled (the default).
//
// - `MLXCEL_PROFILE_BLOCKS`: attribute single-token decode wall-clock between
//   the attention and MLP (SwiGLU) sub-blocks. Active profiling `eval()`s the
//   sub-block outputs, which serializes the lazy graph; use only for analysis.
// - `MLXCEL_PROFILE_FORWARD`: split single-token decode into graph-build versus
//   GPU-eval time for the whole forward.

fn profile_blocks_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MLXCEL_PROFILE_BLOCKS").is_some())
}

fn profile_forward_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MLXCEL_PROFILE_FORWARD").is_some())
}

/// Per-block decode timing accumulator. Constructed only when
/// `MLXCEL_PROFILE_BLOCKS` is set for a single-token decode step.
#[derive(Default)]
struct BlockTiming {
    attn_ns: u128,
    mlp_ns: u128,
}

impl BlockTiming {
    fn report(&self) {
        let total = (self.attn_ns + self.mlp_ns).max(1);
        eprintln!(
            "[BLOCKS] attn:{:.3}ms({:.0}%) mlp:{:.3}ms({:.0}%) total:{:.3}ms",
            self.attn_ns as f64 / 1e6,
            self.attn_ns as f64 * 100.0 / total as f64,
            self.mlp_ns as f64 / 1e6,
            self.mlp_ns as f64 * 100.0 / total as f64,
            total as f64 / 1e6,
        );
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
    pub rope_dims: i32,
    pub rope_base: f32,
}

impl Attention {
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // `UnifiedLinear::from_weights` loads `{name}.bias` only when present.
        // q/k/v carry a bias (attention_bias = true); o_proj does not
        // (attention_out_bias = false), so the split bias resolves itself.
        let q_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.q_proj", prefix), group_size, bits)?;
        let k_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.k_proj", prefix), group_size, bits)?;
        let v_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.v_proj", prefix), group_size, bits)?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let head_dim = args.head_dim() as i32;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_key_value_heads as i32,
            head_dim,
            // Standard scaled-dot-product scale, not a config multiplier.
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim,
            rope_base: args.rope_theta,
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

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;

        // Plain RoPE with `rope_theta`; "default" rope_scaling applies no scaling.
        let q = mlxcel_core::fast_rope(&q, self.rope_dims, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.rope_dims, false, self.rope_base, 1.0, offset);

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
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        self.o_proj.forward(&attn_out)
    }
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
            mlxcel_core::fast_rope_batched(q, self.rope_dims, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.rope_dims, false, self.rope_base, 1.0, offsets),
        )
    }
}

// MLP (SwiGLU).
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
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

    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Transformer block with standard residuals (no scalar multipliers).
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm: RMSNorm::new(input_norm_weight, args.rms_norm_eps),
            post_attention_layernorm: RMSNorm::new(post_norm_weight, args.rms_norm_eps),
        })
    }

    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_timed(x, cache, mask, None)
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
            caches, seq_len, 0, "seed-oss", layer_idx,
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
        let ff = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff)
    }

    /// Block forward with optional per-sub-block timing. The production path
    /// passes `None`, which keeps the body identical to a plain forward (no
    /// extra `eval()` or `Instant`). When `timing` is `Some`, the attention and
    /// MLP outputs are `eval()`d to attribute wall-clock time to each.
    fn forward_timed(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
        mut timing: Option<&mut BlockTiming>,
    ) -> UniquePtr<MlxArray> {
        // h = x + self_attn(input_layernorm(x))
        let attn_start = timing.as_ref().map(|_| Instant::now());
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);
        if let Some(t) = timing.as_mut() {
            mlxcel_core::eval(&h);
            t.attn_ns += attn_start.unwrap().elapsed().as_nanos();
        }

        // out = h + mlp(post_attention_layernorm(h))
        let mlp_start = timing.as_ref().map(|_| Instant::now());
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        let out = mlxcel_core::add(&h, &ff_out);
        if let Some(t) = timing.as_mut() {
            mlxcel_core::eval(&out);
            t.mlp_ns += mlp_start.unwrap().elapsed().as_nanos();
        }
        out
    }
}

// Seed-OSS model.
pub struct SeedOssModel {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    /// Separate head when embeddings are untied (Seed-OSS); `None` falls back to
    /// `embed_tokens.as_linear`.
    pub lm_head: Option<UnifiedLinear>,
}

impl SeedOssModel {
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
        // Decode profiling is off by default: the cached flags resolve to two
        // atomic loads and `array_shape` is only queried when a flag is set, so
        // the steady-state decode path is unchanged.
        let profiling = profile_blocks_enabled() || profile_forward_enabled();
        let is_decode = profiling && mlxcel_core::array_shape(input_ids)[1] == 1;
        let profile_blocks = is_decode && profile_blocks_enabled();
        let profile_forward = is_decode && !profile_blocks;
        let build_start = profile_forward.then(Instant::now);

        let mut h = self.embed_tokens.forward(input_ids);
        let mut timing = profile_blocks.then(BlockTiming::default);

        let n = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward_timed(&h, &mut caches[i], mask, timing.as_mut());
            pipeline_hint(&h, i, n);
        }
        let h = mlxcel_core::generate::select_row(h, row);

        let h = self.norm.forward(&h);

        // No logit multiplier for Seed-OSS.
        let logits = if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        };

        if let Some(t) = timing {
            t.report();
        }
        if let Some(start) = build_start {
            let build_ms = start.elapsed().as_nanos() as f64 / 1e6;
            let eval_start = Instant::now();
            mlxcel_core::eval(&logits);
            let eval_ms = eval_start.elapsed().as_nanos() as f64 / 1e6;
            eprintln!(
                "[FORWARD] build:{:.3}ms eval:{:.3}ms total:{:.3}ms",
                build_ms,
                eval_ms,
                build_ms + eval_ms,
            );
        }

        logits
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
                "Seed-OSS",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, layer_idx, mask);
        }
        let h = self.norm.forward(&h);
        if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(&h)
        } else {
            self.embed_tokens.as_linear(&h)
        }
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        let mut weights = crate::models::load_text_weights(model_dir, None)?;

        // Tied embeddings reuse `embed_tokens` as the head; drop any stray
        // `lm_head.weight` so the untied branch is not taken by accident
        // (mirrors the reference `sanitize`). Seed-OSS is untied, so this is a
        // no-op for the validation checkpoint.
        if args.tie_word_embeddings {
            weights.remove("lm_head.weight");
        }

        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            layers.push(TransformerBlock::from_weights(weights, args, i)?);
        }

        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Untied (Seed-OSS): load `lm_head`. Tied: reuse the embedding.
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
impl LanguageModel for SeedOssModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        SeedOssModel::forward(self, input_ids, caches, mask)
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
        SeedOssModel::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("seed_oss")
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
