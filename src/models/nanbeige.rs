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

//! Nanbeige4.2 (`model_type: nanbeige`, `NanbeigeForCausalLM`): a looped
//! Llama decoder, ported from `mlx_lm/models/nanbeige.py`
//! (ml-explore/mlx-lm#1597).
//!
//! One stack of Llama blocks (shared weights, loaded once) runs
//! `effective_num_loops` times over the same tokens. Each loop has its own KV
//! caches: loop `i` uses slots `[i * n_layers, (i + 1) * n_layers)` of one flat
//! cache vector, so the engine's dense cache machinery (prompt-cache snapshot
//! and adopt, batched decode, trim) handles the model like any other dense
//! transformer whose depth is `effective_num_loops * n_layers`. That is also
//! what [`LanguageModel::num_layers`] reports: every consumer of that count
//! (KV mode tables, paged pool sizing, block-budget admission) uses it as the
//! length of the cache vector. `model.norm` runs after every loop unless
//! `skip_loop_final_norm`, which applies it once at the end instead.
//!
//! All loops reprocess the same tokens, so they see the same position
//! offsets and share the one causal mask the caller passes (upstream builds it
//! from cache slot 0, and every slot holds the same length).

use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use std::path::Path;

use crate::models::llama3::TransformerBlock;

#[path = "nanbeige_config.rs"]
mod config;
pub use config::{MAX_CACHE_SLOTS, ModelArgs, UNSUPPORTED_FLAGS};

/// Precomputed rotary frequencies some exports carry; upstream drops them.
const ROTARY_INV_FREQ: &str = "self_attn.rotary_emb.inv_freq";

pub struct NanbeigeModel {
    embed_tokens: UnifiedEmbedding,
    layers: Vec<TransformerBlock>,
    norm: RMSNorm,
    lm_head: UnifiedLinear,
    num_loops: usize,
    skip_loop_final_norm: bool,
    eos_token_ids: Vec<i32>,
}

impl NanbeigeModel {
    /// Layer-stack passes per forward (`effective_num_loops`).
    pub fn num_loops(&self) -> usize {
        self.num_loops
    }

    /// KV caches one sequence needs: `num_loops * n_layers`.
    pub fn cache_slots(&self) -> usize {
        self.num_loops * self.layers.len()
    }

    fn check_caches(&self, available: usize) {
        assert!(
            available >= self.cache_slots(),
            "Nanbeige needs {} KV caches ({} loops x {} layers), got {available}",
            self.cache_slots(),
            self.num_loops,
            self.layers.len()
        );
    }

    /// Embeddings (or the caller's), every loop of the layer stack and the
    /// final norm: the normalized hidden state `[B, L, hidden]`.
    pub fn hidden_states(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.check_caches(caches.len());
        let mut h = match input_embeddings {
            Some(embeds) => mlxcel_core::copy(embeds),
            None => self.embed_tokens.forward(input_ids),
        };
        let n = self.layers.len();
        for loop_idx in 0..self.num_loops {
            let loop_caches = &mut caches[loop_idx * n..(loop_idx + 1) * n];
            for (layer, cache) in self.layers.iter().zip(loop_caches.iter_mut()) {
                h = layer.forward(&h, cache, mask);
            }
            if !self.skip_loop_final_norm {
                h = self.norm.forward(&h);
            }
        }
        if self.skip_loop_final_norm {
            h = self.norm.forward(&h);
        }
        h
    }

    pub fn forward(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        self.lm_head.forward(&h)
    }

    /// Logits `[B, 1, vocab]` for `last_pos` only. Every loop attends over all
    /// positions, so the row is taken after the last norm, where each position
    /// is independent.
    pub fn last_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.lm_head.forward(&row)
    }

    /// Batched decode: batched projections and MLPs, per-sequence attention,
    /// with loop `i` reading slot `i * n_layers + j` of every row.
    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        let n = self.layers.len();
        for loop_idx in 0..self.num_loops {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let slot = loop_idx * n + layer_idx;
                let mut caches = crate::models::batched_decode_cache::collect_layer_caches(
                    batch_caches,
                    "Nanbeige",
                    slot,
                );
                h = layer.forward_batched(&h, &mut caches, mask);
            }
            if !self.skip_loop_final_norm {
                h = self.norm.forward(&h);
            }
        }
        if self.skip_loop_final_norm {
            h = self.norm.forward(&h);
        }
        self.lm_head.forward(&h)
    }

    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.cache_slots()).map(|_| KVCache::new()).collect()
    }

    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();
        let config_str = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;
        args.base.set_checkpoint_label(model_dir);
        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(&weights, &args)?;
        Ok((model, args))
    }

    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        args.validate()?;
        let sanitized;
        let weights = if weights.keys().any(|k| k.contains(ROTARY_INV_FREQ)) {
            sanitized = sanitize_weights(weights);
            &sanitized
        } else {
            weights
        };
        let base = &args.base;
        let (gs, bits) = (args.group_size(), args.bits());
        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            gs,
            bits,
            base.vocab_size,
            base.hidden_size,
        )?;
        // One frequency table for every layer, as `Llama3Model` resolves it.
        let rope = base.rope_scaling_kind();
        let layers = (0..base.num_hidden_layers)
            .map(|i| TransformerBlock::from_weights_with_rope(weights, base, i, &rope))
            .collect::<Result<Vec<_>, _>>()?;
        let norm_weight = weights
            .get("model.norm.weight")
            .ok_or_else(|| "Weight not found: model.norm.weight".to_string())?;
        let norm = RMSNorm::new(mlxcel_core::copy(norm_weight), base.rms_norm_eps);
        let head_prefix = if base.tie_word_embeddings {
            "model.embed_tokens"
        } else {
            "lm_head"
        };
        let lm_head = UnifiedLinear::from_weights_with_input_width(
            weights,
            head_prefix,
            gs,
            bits,
            base.hidden_size,
        )?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            num_loops: args.effective_num_loops(),
            skip_loop_final_norm: args.skip_loop_final_norm,
            eos_token_ids: base.eos_token_ids(),
        })
    }
}

/// Drop the precomputed rotary frequencies, as upstream `sanitize` does.
pub fn sanitize_weights(weights: &WeightMap) -> WeightMap {
    weights
        .iter()
        .filter(|(k, _)| !k.contains(ROTARY_INV_FREQ))
        .map(|(k, v)| (k.clone(), mlxcel_core::copy(v)))
        .collect()
}

impl LanguageModel for NanbeigeModel {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        NanbeigeModel::forward(self, input_ids, None, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        NanbeigeModel::forward(self, input_ids, input_embeddings, caches, mask)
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
        Some(self.last_logits(input_ids, input_embeddings, caches, mask, last_pos))
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.embed_tokens.forward(input_ids))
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
        NanbeigeModel::make_caches(self)
    }

    /// The cache vector length, `effective_num_loops * n_layers`, not the
    /// decoder depth: KV mode tables, the paged pool, block-budget admission
    /// and detached-cache validation all size per-sequence state from it.
    fn num_layers(&self) -> usize {
        self.cache_slots()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }
}

#[cfg(test)]
#[path = "nanbeige_tests.rs"]
mod tests;
