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

//! GPT-J: parallel attention and MLP with one shared affine LayerNorm.

use super::gpt2::{EosTokenId, Quantization, layer_norm_from_weights, validate_embedding_table};
use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, LayerNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct GptJConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub n_positions: usize,
    /// MLP width; HF `GPTJConfig` uses `4 * n_embd` when it is null or absent.
    pub n_inner: Option<usize>,
    pub rotary_dim: Option<usize>,
    pub layer_norm_epsilon: f32,
    pub vocab_size: usize,
    pub eos_token_id: Option<EosTokenId>,
    pub quantization: Option<Quantization>,
}

impl Default for GptJConfig {
    fn default() -> Self {
        Self {
            n_embd: 4096,
            n_head: 16,
            n_layer: 28,
            n_positions: 2048,
            n_inner: None,
            rotary_dim: Some(64),
            layer_norm_epsilon: 1e-5,
            vocab_size: 50400,
            eos_token_id: Some(EosTokenId::Single(50256)),
            quantization: None,
        }
    }
}

impl GptJConfig {
    pub fn inner_dim(&self) -> usize {
        self.n_inner.unwrap_or(4 * self.n_embd)
    }

    pub fn validate(&self) -> Result<(), String> {
        for (name, value, limit) in [
            ("n_embd", self.n_embd, 65536),
            ("n_layer", self.n_layer, 1024),
            ("n_positions", self.n_positions, 1 << 22),
            ("vocab_size", self.vocab_size, 1 << 24),
        ] {
            if !(1..=limit).contains(&value) {
                return Err(format!(
                    "GPT-J {name} ({value}) must be between 1 and {limit}"
                ));
            }
        }
        if let Some(inner) = self.n_inner
            && !(1..=1 << 20).contains(&inner)
        {
            return Err(format!(
                "GPT-J n_inner ({inner}) must be between 1 and {}",
                1 << 20
            ));
        }
        if self.n_head == 0 || !self.n_embd.is_multiple_of(self.n_head) {
            return Err(format!(
                "GPT-J n_embd ({}) must be divisible by nonzero n_head ({})",
                self.n_embd, self.n_head
            ));
        }
        let head_dim = self.n_embd / self.n_head;
        let rotary = self.rotary_dim.unwrap_or(head_dim);
        if rotary == 0 || rotary > head_dim || !rotary.is_multiple_of(2) {
            return Err(format!(
                "GPT-J rotary_dim ({rotary}) must be even and between 2 and {head_dim}"
            ));
        }
        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err("GPT-J layer_norm_epsilon must be finite and positive".into());
        }
        if let Some(q) = &self.quantization {
            mlxcel_core::layers::validate_quantization_params(q.group_size, q.bits)?;
        }
        Ok(())
    }
}

/// Normalize raw HF names without copying the underlying arrays.
fn sanitize_weights(weights: &mut WeightMap) {
    weights.retain(|key, _| {
        let layer = key
            .strip_prefix("transformer.h.")
            .or_else(|| key.strip_prefix("model.h."));
        !layer
            .and_then(|s| s.split_once('.'))
            .is_some_and(|(index, suffix)| {
                index.parse::<usize>().is_ok() && matches!(suffix, "attn.bias" | "attn.masked_bias")
            })
    });
    let raw_keys: Vec<_> = weights
        .keys()
        .filter(|key| key.starts_with("transformer."))
        .cloned()
        .collect();
    for key in raw_keys {
        let value = weights.remove(&key).unwrap();
        weights
            .entry(format!("model.{}", &key["transformer.".len()..]))
            .or_insert(value);
    }
}

struct Block {
    ln_1: LayerNorm,
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    out_proj: UnifiedLinear,
    fc_in: UnifiedLinear,
    fc_out: UnifiedLinear,
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    scale: f32,
}

impl Block {
    fn rotate(
        &self,
        x: &MlxArray,
        rope: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if self.rotary_dim == self.head_dim {
            return rope(x);
        }
        let rotated = rope(&mlxcel_core::slice_last_dim(x, 0, self.rotary_dim));
        let tail = mlxcel_core::slice_last_dim(x, self.rotary_dim, self.head_dim);
        mlxcel_core::concatenate(&rotated, &tail, -1)
    }

    fn finish(&self, x: &MlxArray, normed: &MlxArray, attention: &MlxArray) -> UniquePtr<MlxArray> {
        let attention = self.out_proj.forward(attention);
        let inner = mlxcel_core::utils::gelu_tanh(&self.fc_in.forward(normed));
        let mlp = self.fc_out.forward(&inner);
        mlxcel_core::add(&mlxcel_core::add(&attention, &mlp), x)
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.ln_1.forward(x);
        let shape = mlxcel_core::array_shape(x);
        let (batch, len) = (shape[0], shape[1]);
        let project = |proj: &UnifiedLinear| {
            let h = mlxcel_core::reshape(
                &proj.forward(&normed),
                &[batch, len, self.heads, self.head_dim],
            );
            mlxcel_core::transpose_axes(&h, &[0, 2, 1, 3])
        };
        let rope = |x: &MlxArray| {
            mlxcel_core::fast_rope(x, self.rotary_dim, true, 10000.0, 1.0, cache.offset)
        };
        let q = self.rotate(&project(&self.q_proj), rope);
        let k = self.rotate(&project(&self.k_proj), rope);
        let (k, v) = cache.update_and_fetch(k, project(&self.v_proj));
        let output = if len > 1 && mask.is_none() {
            mlxcel_core::causal_attention(&q, &k, &v, self.scale, 0.0, 0)
        } else {
            mlxcel_core::layers::attention(&q, &k, &v, self.scale, mask, 0.0, 0)
        };
        let output =
            mlxcel_core::reshape(&mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]), &shape);
        self.finish(x, &normed, &output)
    }
}

impl SplitAttention for Block {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.heads,
            num_kv_heads: self.heads,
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
        let rope = |x: &MlxArray| {
            mlxcel_core::fast_rope_batched(x, self.rotary_dim, true, 10000.0, 1.0, offsets)
        };
        (self.rotate(q, rope), self.rotate(k, rope))
    }
}

pub struct GptJModel {
    wte: UnifiedEmbedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    lm_head: UnifiedLinear,
    eos: Vec<i32>,
}

impl GptJModel {
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, GptJConfig), String> {
        let dir = model_dir.as_ref();
        let json = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let json = crate::models::sanitize_config_json(&json);
        let args: GptJConfig =
            serde_json::from_str(&json).map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.validate()?;
        let mut weights = super::load_text_weights(dir, None)?;
        sanitize_weights(&mut weights);
        Ok((Self::from_weights(&weights, &args)?, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &GptJConfig) -> Result<Self, String> {
        args.validate()?;
        // Config-backed callers may provide raw HF weights directly.
        let root = if weights.contains_key("model.wte.weight") {
            "model"
        } else {
            "transformer"
        };
        let (group, bits) = args
            .quantization
            .as_ref()
            .map_or((64, 4), |q| (q.group_size, q.bits));
        let dim = args.n_embd;
        let inner = args.inner_dim();
        let head_dim = (dim / args.n_head) as i32;
        let wte_key = format!("{root}.wte");
        let wte = UnifiedEmbedding::from_weights(weights, &wte_key, group, bits)?;
        validate_embedding_table(&wte, &wte_key, args.vocab_size, "vocab_size", dim, "n_embd")?;
        let linear = |key: &str, input, output, bias| {
            let bias_key = format!("{key}.bias");
            if weights.contains_key(&bias_key) != bias {
                return Err(format!(
                    "{} {bias_key}",
                    if bias { "Missing" } else { "Unexpected" }
                ));
            }
            let proj = super::gpt_neox::load_linear(weights, key, input, output, group, bits)?;
            proj.check_input_width(key, input)?;
            Ok(proj)
        };
        let norm = |key: &str| {
            if !weights.contains_key(&format!("{key}.bias")) {
                return Err(format!("Missing {key}.bias"));
            }
            layer_norm_from_weights(weights, key, dim, args.layer_norm_epsilon)
        };
        let mut blocks = Vec::with_capacity(args.n_layer);
        for i in 0..args.n_layer {
            let prefix = format!("{root}.h.{i}");
            let attn = |name| linear(&format!("{prefix}.attn.{name}"), dim, dim, false);
            blocks.push(Block {
                ln_1: norm(&format!("{prefix}.ln_1"))?,
                q_proj: attn("q_proj")?,
                k_proj: attn("k_proj")?,
                v_proj: attn("v_proj")?,
                out_proj: attn("out_proj")?,
                fc_in: linear(&format!("{prefix}.mlp.fc_in"), dim, inner, true)?,
                fc_out: linear(&format!("{prefix}.mlp.fc_out"), inner, dim, true)?,
                heads: args.n_head as i32,
                head_dim,
                rotary_dim: args.rotary_dim.map_or(head_dim, |d| d as i32),
                scale: (head_dim as f32).sqrt().recip(),
            });
        }
        let eos = match &args.eos_token_id {
            Some(EosTokenId::Single(id)) => vec![*id],
            Some(EosTokenId::Multiple(ids)) => ids.clone(),
            None => vec![],
        };
        Ok(Self {
            wte,
            blocks,
            ln_f: norm(&format!("{root}.ln_f"))?,
            lm_head: linear("lm_head", dim, args.vocab_size, true)?,
            eos,
        })
    }

    fn embed(&self, ids: &MlxArray) -> UniquePtr<MlxArray> {
        let x = self.wte.forward(ids);
        // MXFP4 embedding lookup returns bf16, but an fp32 affine norm
        // promotes the reference block (including its residual) to fp32.
        // CUDA's bf16-preserving promotion table otherwise rounds every block.
        if mlxcel_core::array_dtype(&x) == mlxcel_core::dtype::BFLOAT16
            && mlxcel_core::array_dtype(&self.blocks[0].ln_1.weight) == mlxcel_core::dtype::FLOAT32
        {
            mlxcel_core::astype(&x, mlxcel_core::dtype::FLOAT32)
        } else {
            x
        }
    }

    fn forward_rows(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut x = self.embed(ids);
        for (idx, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &mut caches[idx], mask);
        }
        self.lm_head.forward(
            &self
                .ln_f
                .forward(&mlxcel_core::generate::select_row(x, row)),
        )
    }

    pub fn forward(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(ids, caches, mask, None)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.blocks.len()).map(|_| KVCache::new()).collect()
    }
}

impl LanguageModel for GptJModel {
    fn forward(
        &self,
        ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        GptJModel::forward(self, ids, caches, mask)
    }
    fn last_row_logits(
        &self,
        ids: &MlxArray,
        embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        embeddings
            .is_none()
            .then(|| self.forward_rows(ids, caches, mask, Some(last_pos)))
    }
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }
    fn forward_batched(
        &self,
        ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, ids, batch_caches, |batch_caches| {
            let mut x = self.embed(ids);
            let len = mlxcel_core::array_shape(ids)[1];
            for (idx, block) in self.blocks.iter().enumerate() {
                let mut caches =
                    super::batched_decode_cache::collect_layer_caches(batch_caches, "GPT-J", idx);
                let metadata = super::batched_decode_cache::uniform_layer_metadata(
                    &caches, len, 0, "GPT-J", idx,
                );
                let normed = block.ln_1.forward(&x);
                let attn = forward_split_attention(
                    block,
                    &block.q_proj.forward(&normed),
                    &block.k_proj.forward(&normed),
                    &block.v_proj.forward(&normed),
                    &mut caches,
                    &metadata,
                    mask,
                );
                x = block.finish(&x, &normed, &attn);
            }
            self.lm_head.forward(&self.ln_f.forward(&x))
        })
    }
    fn make_caches(&self) -> Vec<KVCache> {
        GptJModel::make_caches(self)
    }
    fn num_layers(&self) -> usize {
        self.blocks.len()
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos.clone()
    }
}

#[cfg(test)]
type ModelArgs = GptJConfig;

#[cfg(test)]
#[path = "gptj_tests.rs"]
mod gptj_tests;
