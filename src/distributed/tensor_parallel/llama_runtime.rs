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

//! In-process tensor-parallel runtime for dense Llama/Qwen-family models.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use mlxcel_core::cache::SequenceId;
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::KVCache;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::{self, ModelType};

use super::{
    EmbeddingMode, ModelShardPlan, MoeShardMode, ShardConfig, ShardSpec, ShardStrategy,
    TensorParallelPlanSummary, compute_shard_spec, resolve_model_shard_plan,
};

/// Keep only hidden row `last_pos` (`[batch, 1, hidden]`) ahead of the final
/// norm and LM head, or pass the hidden state through when `None`. The norm,
/// the head and any logit softcap act on each position independently, so the
/// projected row equals the full forward's row at `last_pos` (#3074).
fn select_last_row(hidden: UniquePtr<MlxArray>, last_pos: Option<usize>) -> UniquePtr<MlxArray> {
    match last_pos {
        Some(pos) => mlxcel_core::generate::logits_at_position(&hidden, pos),
        None => hidden,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorParallelRuntimeKind {
    LlamaStyle,
    Qwen3,
    Qwen3Moe,
    Qwen35,
    Gemma3,
    Gemma4,
    Ernie45,
    HunyuanV1Dense,
}

#[derive(Debug, Clone)]
pub struct TensorParallelRuntimeSupport {
    pub kind: TensorParallelRuntimeKind,
    pub summary: TensorParallelPlanSummary,
    pub force_no_batch: bool,
}

impl TensorParallelRuntimeSupport {
    /// The MoE shard mode the resolved runtime actually runs, which is what a
    /// caller should report. The Qwen3 MoE runtime always splits each expert's
    /// FFN across ranks (#3730), whatever `--tp-moe-mode` asked for; every
    /// other runtime keeps the requested mode.
    #[must_use]
    pub fn effective_moe_mode(&self) -> MoeShardMode {
        match self.kind {
            TensorParallelRuntimeKind::Qwen3Moe => MoeShardMode::WithinExpert,
            _ => self.summary.shard_config.moe_mode,
        }
    }
}

pub struct TensorParallelLlamaModel {
    ranks: Vec<crate::models::Llama3Model>,
    num_layers_per_rank: usize,
    prefer_precise_reduction: bool,
}

impl TensorParallelLlamaModel {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::LlamaStyle,
            "tensor-parallel Llama-style runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut args: crate::models::llama3::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse llama config")?;
        args.set_checkpoint_label(model_dir);
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        let mut model = Self::from_full_weights(&args, &weights, &support.summary.plan)?;
        // `config.json` alone may miss the ids `generation_config.json` and
        // `tokenizer_config.json` declare (#2729).
        model.set_eos_token_ids(crate::loading::merged_eos_token_ids(
            args.eos_token_ids(),
            model_dir,
        ));
        Ok(model)
    }

    /// Replace the end-of-sequence ids every rank reports.
    pub fn set_eos_token_ids(&mut self, ids: Vec<i32>) {
        for rank in &mut self.ranks {
            rank.set_eos_token_ids(ids.clone());
        }
    }

    fn from_full_weights(
        args: &crate::models::llama3::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_weight_map(weights, plan, rank)?;
            let rank_args = local_llama_args(args, plan)?;
            let rank_model = crate::models::Llama3Model::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            num_layers_per_rank: args.num_hidden_layers,
            prefer_precise_reduction: args.tie_word_embeddings,
        })
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_rank_caches = split_batched_rank_caches(
            batch_caches,
            self.num_layers_per_rank,
            self.ranks.len(),
            "tensor-parallel Llama",
        );
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut KVCache> = row_rank_caches
                        .iter_mut()
                        .map(|row| &mut row[rank_idx][layer_idx])
                        .collect();
                    let (q, k, v) = rank.layers[layer_idx]
                        .self_attn
                        .qkv_proj
                        .forward(&attn_norm);
                    let seq_len = mlxcel_core::array_shape(&q)[1];
                    let context = format!("tensor-parallel Llama rank {rank_idx}");
                    let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
                        &caches, seq_len, 0, &context, layer_idx,
                    );
                    let hidden = mlxcel_core::batched_decode::forward_split_attention(
                        &rank.layers[layer_idx].self_attn,
                        &q,
                        &k,
                        &v,
                        &mut caches,
                        &metadata,
                        mask,
                    );
                    rank.layers[layer_idx].self_attn.o_proj.forward(&hidden)
                })
                .collect();
            let attn_out = if self.prefer_precise_reduction {
                reduce_sum_f32(attn_parts)
            } else {
                reduce_sum(attn_parts)
            };
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = if self.prefer_precise_reduction {
                reduce_sum_f32(ffn_parts)
            } else {
                reduce_sum(ffn_parts)
            };
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = self.ranks[0].norm.forward(&h);
        self.ranks[0].lm_head.forward(&h)
    }
}

impl TensorParallelLlamaModel {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut rank_caches = split_rank_caches(caches, self.num_layers_per_rank, self.ranks.len())
            .expect("tensor-parallel caches must match num_layers");
        let mut h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.ranks[0].embed_tokens.forward(input_ids),
        };

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        &mut caches[layer_idx],
                        mask,
                    )
                })
                .collect();
            let attn_out = if self.prefer_precise_reduction {
                reduce_sum_f32(attn_parts)
            } else {
                reduce_sum(attn_parts)
            };
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = if self.prefer_precise_reduction {
                reduce_sum_f32(ffn_parts)
            } else {
                reduce_sum(ffn_parts)
            };
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        self.ranks[0].lm_head.forward(&h)
    }
}

impl LanguageModel for TensorParallelLlamaModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank * self.ranks.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.ranks[0].eos_token_ids()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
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

pub struct TensorParallelQwen3Model {
    ranks: Vec<crate::models::Qwen3Model>,
    num_layers_per_rank: usize,
}

impl TensorParallelQwen3Model {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Qwen3,
            "tensor-parallel Qwen3 runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut args: crate::models::qwen3::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse qwen3 config")?;
        args.set_checkpoint_label(model_dir);
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::qwen3::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_weight_map(weights, plan, rank)?;
            let rank_args = local_qwen3_args(args, plan)?;
            let rank_model = crate::models::Qwen3Model::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn final_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.ranks[0].lm_head {
            lm_head.forward(hidden)
        } else {
            self.ranks[0].embed_tokens.as_linear(hidden)
        }
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_rank_caches = split_batched_rank_caches(
            batch_caches,
            self.num_layers_per_rank,
            self.ranks.len(),
            "tensor-parallel Qwen3",
        );
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut KVCache> = row_rank_caches
                        .iter_mut()
                        .map(|row| &mut row[rank_idx][layer_idx])
                        .collect();
                    let (q, k, v) = rank.layers[layer_idx]
                        .self_attn
                        .qkv_proj
                        .forward(&attn_norm);
                    let seq_len = mlxcel_core::array_shape(&q)[1];
                    let context = format!("tensor-parallel Qwen3 rank {rank_idx}");
                    let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
                        &caches, seq_len, 0, &context, layer_idx,
                    );
                    let hidden = mlxcel_core::batched_decode::forward_split_attention(
                        &rank.layers[layer_idx].self_attn,
                        &q,
                        &k,
                        &v,
                        &mut caches,
                        &metadata,
                        mask,
                    );
                    rank.layers[layer_idx].self_attn.o_proj.forward(&hidden)
                })
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(attn_parts));

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(ffn_parts));
        }

        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

pub struct TensorParallelQwen35Model {
    ranks: Vec<crate::models::Qwen35Model>,
    full_linear_out_projs: Vec<Option<mlxcel_core::layers::UnifiedLinear>>,
    full_attention_out_projs: Vec<Option<mlxcel_core::layers::UnifiedLinear>>,
    full_mlp_down_projs: Vec<mlxcel_core::layers::UnifiedLinear>,
    rank_caches: RefCell<HashMap<usize, Vec<Vec<crate::models::qwen3_next::Qwen3NextCache>>>>,
    num_layers_per_rank: usize,
}

impl TensorParallelQwen35Model {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Qwen35,
            "tensor-parallel Qwen3.5 runtime cannot load {:?}",
            support.summary.model_type
        );

        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let config_json: serde_json::Value =
            serde_json::from_str(&config_str).context("failed to parse qwen3.5 config json")?;
        // A Prism Hadamard pack rotates every packed projection on its input
        // axis. Sharding the packed plane does not shard the sign vectors, so
        // the per-rank rotation would be wrong. Reject rather than decode in
        // the wrong basis.
        if mlxcel_core::hadamard::manifest_from_config(&config_json)
            .map_err(anyhow::Error::msg)?
            .is_some()
        {
            bail!(
                "prism_hadamard_qwen35 packs are not supported by tensor parallelism \
                 (the Hadamard sign vectors are not sharded)"
            );
        }
        let mut text_config = config_json
            .get("text_config")
            .cloned()
            .unwrap_or_else(|| config_json.clone());
        if text_config.get("quantization").is_none()
            && let Some(quantization) = config_json.get("quantization")
        {
            text_config
                .as_object_mut()
                .expect("qwen3.5 config must be an object")
                .insert("quantization".to_string(), quantization.clone());
        }
        let args: crate::models::qwen3_5::Qwen35Config =
            serde_json::from_value(text_config).context("failed to parse qwen3.5 config")?;
        args.validate_supported()?;
        let mut weights = load_qwen35_tp_text_weights(model_dir, &config_json, &args)?;
        ensure_qwen35_lm_head_weights(&mut weights);
        models::annotate_dense_fp4_execution(&mut weights, Some(&config_json), Some(model_dir))
            .map_err(anyhow::Error::msg)?;
        let mrope = qwen35_mrope_params(&args);
        Self::from_full_weights(&args, &weights, &support.summary.plan, mrope)
    }

    fn from_full_weights(
        args: &crate::models::qwen3_5::Qwen35Config,
        weights: &WeightMap,
        plan: &ModelShardPlan,
        mrope: Option<(Vec<i32>, f32, usize)>,
    ) -> Result<Self> {
        ensure!(
            args.num_experts == 0,
            "tensor-parallel runtime currently supports dense Qwen3.5 models only"
        );

        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_qwen35_weight_map(weights, plan, rank, args)?;
            let rank_args = local_qwen35_args(args, plan)?;
            let mut rank_model =
                crate::models::Qwen35Model::from_weights(&rank_weights, &rank_args)
                    .map_err(anyhow::Error::msg)?;
            if let Some((ref mrope_section, rope_theta, rope_dims)) = mrope {
                rank_model.set_mrope(mrope_section.clone(), rope_theta, rope_dims);
            }
            ranks.push(rank_model);
        }

        let full_linear_out_projs = (0..args.num_hidden_layers)
            .map(|layer_idx| {
                if args.is_linear_layer(layer_idx) {
                    Ok(Some(
                        mlxcel_core::layers::UnifiedLinear::from_weights(
                            weights,
                            &format!("model.layers.{layer_idx}.linear_attn.out_proj"),
                            args.group_size(),
                            args.bits(),
                        )
                        .map_err(anyhow::Error::msg)?,
                    ))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let full_attention_out_projs = (0..args.num_hidden_layers)
            .map(|layer_idx| {
                if args.is_linear_layer(layer_idx) {
                    Ok(None)
                } else {
                    Ok(Some(
                        mlxcel_core::layers::UnifiedLinear::from_weights(
                            weights,
                            &format!("model.layers.{layer_idx}.self_attn.o_proj"),
                            args.group_size(),
                            args.bits(),
                        )
                        .map_err(anyhow::Error::msg)?,
                    ))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let full_mlp_down_projs = (0..args.num_hidden_layers)
            .map(|layer_idx| {
                mlxcel_core::layers::UnifiedLinear::from_weights(
                    weights,
                    &format!("model.layers.{layer_idx}.mlp.down_proj"),
                    args.group_size(),
                    args.bits(),
                )
                .map_err(anyhow::Error::msg)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            ranks,
            full_linear_out_projs,
            full_attention_out_projs,
            full_mlp_down_projs,
            rank_caches: RefCell::new(HashMap::new()),
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn final_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.ranks[0].lm_head {
            lm_head.forward(hidden)
        } else {
            self.ranks[0].embed_tokens.as_linear(hidden)
        }
    }

    fn fresh_rank_caches(&self) -> Vec<Vec<crate::models::qwen3_next::Qwen3NextCache>> {
        self.ranks
            .iter()
            .map(|rank| {
                rank.layers
                    .iter()
                    .map(|layer| {
                        if layer.is_linear {
                            crate::models::qwen3_next::Qwen3NextCache::Linear(
                                crate::models::gated_delta::GatedDeltaCache::new(),
                            )
                        } else {
                            crate::models::qwen3_next::Qwen3NextCache::Attention(KVCache::new())
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn cache_key(caches: &[KVCache]) -> usize {
        caches.as_ptr() as usize
    }

    fn sequence_needs_reset(
        external_caches: &[KVCache],
        rank_caches: &[Vec<crate::models::qwen3_next::Qwen3NextCache>],
    ) -> bool {
        external_caches.iter().all(|cache| cache.offset == 0)
            && rank_caches
                .iter()
                .flatten()
                .any(|cache| qwen3_next_cache_offset_ref(cache) > 0)
    }

    fn sync_external_offsets(
        external_caches: &mut [KVCache],
        rank_caches: &[crate::models::qwen3_next::Qwen3NextCache],
    ) {
        for (external, internal) in external_caches.iter_mut().zip(rank_caches.iter()) {
            external.offset = qwen3_next_cache_offset_ref(internal);
        }
    }

    fn rank_caches_for_key<'a>(
        &'a self,
        cache_key: usize,
        external_caches: &[KVCache],
    ) -> std::cell::RefMut<'a, Vec<Vec<crate::models::qwen3_next::Qwen3NextCache>>> {
        let needs_reset = {
            let cache_sets = self.rank_caches.borrow();
            cache_sets
                .get(&cache_key)
                .is_some_and(|rank_caches| Self::sequence_needs_reset(external_caches, rank_caches))
        };

        let mut cache_sets = self.rank_caches.borrow_mut();
        if needs_reset || !cache_sets.contains_key(&cache_key) {
            cache_sets.insert(cache_key, self.fresh_rank_caches());
        }
        std::cell::RefMut::map(cache_sets, |cache_sets| {
            cache_sets
                .get_mut(&cache_key)
                .expect("qwen3.5 sequence cache entry must exist")
        })
    }

    fn take_rank_cache_rows(
        &self,
        batch_caches: &mut [&mut [KVCache]],
    ) -> Vec<(usize, Vec<Vec<crate::models::qwen3_next::Qwen3NextCache>>)> {
        let mut cache_sets = self.rank_caches.borrow_mut();
        let mut seen = HashSet::with_capacity(batch_caches.len());
        batch_caches
            .iter_mut()
            .enumerate()
            .map(|(row_idx, external)| {
                let key = Self::cache_key(external);
                assert!(
                    seen.insert(key),
                    "tensor-parallel Qwen3.5 batch reuses cache storage at row {row_idx}"
                );
                let cached = cache_sets.remove(&key);
                let rank_caches = match cached {
                    Some(caches) if !Self::sequence_needs_reset(external, &caches) => caches,
                    _ => self.fresh_rank_caches(),
                };
                (key, rank_caches)
            })
            .collect()
    }

    fn restore_rank_cache_rows(
        &self,
        rows: Vec<(usize, Vec<Vec<crate::models::qwen3_next::Qwen3NextCache>>)>,
    ) {
        let mut cache_sets = self.rank_caches.borrow_mut();
        for (key, caches) in rows {
            cache_sets.insert(key, caches);
        }
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_states = self.take_rank_cache_rows(batch_caches);
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    match &rank.layers[layer_idx].attention {
                        crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn) => {
                            let mut caches: Vec<
                                &mut crate::models::gated_delta::GatedDeltaCache,
                            > = row_states
                                .iter_mut()
                                .map(|(_, ranks)| match &mut ranks[rank_idx][layer_idx] {
                                    crate::models::qwen3_next::Qwen3NextCache::Linear(cache) => {
                                        cache
                                    }
                                    _ => unreachable!(
                                        "Qwen3.5 TP linear-attention cache/layout mismatch at rank {rank_idx}, layer {layer_idx}"
                                    ),
                                })
                                .collect();
                            qwen35_linear_forward_batched(attn, &attn_norm, mask, &mut caches)
                        }
                        crate::models::qwen3_5::Qwen35AttentionVariant::FullAttention(attn) => {
                            let mut caches: Vec<&mut KVCache> = row_states
                                .iter_mut()
                                .map(|(_, ranks)| match &mut ranks[rank_idx][layer_idx] {
                                    crate::models::qwen3_next::Qwen3NextCache::Attention(cache) => {
                                        cache
                                    }
                                    _ => unreachable!(
                                        "Qwen3.5 TP full-attention cache/layout mismatch at rank {rank_idx}, layer {layer_idx}"
                                    ),
                                })
                                .collect();
                            let context = format!("tensor-parallel Qwen3.5 rank {rank_idx}");
                            attn.forward_hidden_batched(
                                &attn_norm,
                                &mut caches,
                                mask,
                                &context,
                                layer_idx,
                            )
                        }
                    }
                })
                .collect();
            let full_hidden = concat_last_dim(attn_parts);
            let attn_out = if self.ranks[0].layers[layer_idx].is_linear {
                self.full_linear_out_projs[layer_idx]
                    .as_ref()
                    .expect("missing Qwen3.5 linear out_proj")
                    .forward(&full_hidden)
            } else {
                self.full_attention_out_projs[layer_idx]
                    .as_ref()
                    .expect("missing Qwen3.5 attention o_proj")
                    .forward(&full_hidden)
            };
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| match &rank.layers[layer_idx].mlp {
                    crate::models::qwen3_5::Qwen35MLPVariant::Dense(mlp) => {
                        mlp.forward_hidden(&ffn_norm)
                    }
                    crate::models::qwen3_5::Qwen35MLPVariant::MoE(_) => {
                        unreachable!("dense Qwen3.5 tensor parallel runtime loaded MoE layer")
                    }
                })
                .collect();
            let ff_hidden = concat_last_dim(ffn_parts);
            let ff_out = self.full_mlp_down_projs[layer_idx].forward(&ff_hidden);
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = self.ranks[0].norm.forward(&h);
        for ((_, rank_caches), external) in row_states.iter().zip(batch_caches.iter_mut()) {
            Self::sync_external_offsets(external, &rank_caches[0]);
        }
        self.restore_rank_cache_rows(row_states);
        self.final_logits(&h)
    }
}

pub struct TensorParallelGemma3Model {
    ranks: Vec<crate::models::Gemma3Model>,
    rank_caches: RefCell<HashMap<usize, Vec<Vec<crate::models::gemma3::Cache>>>>,
    num_layers_per_rank: usize,
}

impl TensorParallelGemma3Model {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Gemma3,
            "tensor-parallel Gemma3 runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: crate::models::gemma3::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse gemma3 config")?;
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::gemma3::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_gemma3_weight_map(weights, plan, rank, args)?;
            let rank_args = local_gemma3_args(args, plan)?;
            let rank_model = crate::models::Gemma3Model::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            rank_caches: RefCell::new(HashMap::new()),
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn fresh_rank_caches(&self) -> Vec<Vec<crate::models::gemma3::Cache>> {
        self.ranks
            .iter()
            .map(crate::models::Gemma3Model::make_caches)
            .collect()
    }

    fn cache_key(caches: &[KVCache]) -> usize {
        caches.as_ptr() as usize
    }

    fn sequence_needs_reset(
        external_caches: &[KVCache],
        rank_caches: &[Vec<crate::models::gemma3::Cache>],
    ) -> bool {
        external_caches.iter().all(|cache| cache.offset == 0)
            && rank_caches
                .iter()
                .flatten()
                .any(|cache| gemma3_cache_offset_ref(cache) > 0)
    }

    fn sync_external_offsets(
        external_caches: &mut [KVCache],
        rank_caches: &[crate::models::gemma3::Cache],
    ) {
        for (external, internal) in external_caches.iter_mut().zip(rank_caches.iter()) {
            external.offset = gemma3_cache_offset_ref(internal);
        }
    }

    fn rank_caches_for_key<'a>(
        &'a self,
        cache_key: usize,
        external_caches: &[KVCache],
    ) -> std::cell::RefMut<'a, Vec<Vec<crate::models::gemma3::Cache>>> {
        let needs_reset = {
            let cache_sets = self.rank_caches.borrow();
            cache_sets
                .get(&cache_key)
                .is_some_and(|rank_caches| Self::sequence_needs_reset(external_caches, rank_caches))
        };

        let mut cache_sets = self.rank_caches.borrow_mut();
        if needs_reset || !cache_sets.contains_key(&cache_key) {
            cache_sets.insert(cache_key, self.fresh_rank_caches());
        }
        std::cell::RefMut::map(cache_sets, |cache_sets| {
            cache_sets
                .get_mut(&cache_key)
                .expect("gemma3 sequence cache entry must exist")
        })
    }

    fn take_rank_cache_rows(
        &self,
        batch_caches: &mut [&mut [KVCache]],
    ) -> Vec<(usize, Vec<Vec<crate::models::gemma3::Cache>>)> {
        let mut cache_sets = self.rank_caches.borrow_mut();
        let mut seen = HashSet::with_capacity(batch_caches.len());
        batch_caches
            .iter_mut()
            .enumerate()
            .map(|(row_idx, external)| {
                let key = Self::cache_key(external);
                assert!(
                    seen.insert(key),
                    "tensor-parallel Gemma3 batch reuses cache storage at row {row_idx}"
                );
                let cached = cache_sets.remove(&key);
                let rank_caches = match cached {
                    Some(caches) if !Self::sequence_needs_reset(external, &caches) => caches,
                    _ => self.fresh_rank_caches(),
                };
                (key, rank_caches)
            })
            .collect()
    }

    fn restore_rank_cache_rows(&self, rows: Vec<(usize, Vec<Vec<crate::models::gemma3::Cache>>)>) {
        let mut cache_sets = self.rank_caches.borrow_mut();
        for (key, caches) in rows {
            cache_sets.insert(key, caches);
        }
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
    ) -> UniquePtr<MlxArray> {
        let mut row_states = self.take_rank_cache_rows(batch_caches);
        let mut h = self.ranks[0].get_embed_tokens(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut crate::models::gemma3::Cache> = row_states
                        .iter_mut()
                        .map(|(_, ranks)| &mut ranks[rank_idx][layer_idx])
                        .collect();
                    rank.layers[layer_idx]
                        .self_attn
                        .forward_batched_decode(&attn_norm, &mut caches)
                })
                .collect();
            let attn_out = reduce_sum_f32(attn_parts);
            let post_attn = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&attn_out);
            h = mlxcel_core::compiled_clip_residual(&h, &post_attn);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .pre_feedforward_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = reduce_sum_f32(ffn_parts);
            let post_ff = self.ranks[0].layers[layer_idx]
                .post_feedforward_layernorm
                .forward(&ff_out);
            h = mlxcel_core::compiled_clip_residual(&h, &post_ff);
        }

        let h = self.ranks[0].norm.forward(&h);
        for ((_, rank_caches), external) in row_states.iter().zip(batch_caches.iter_mut()) {
            Self::sync_external_offsets(external, &rank_caches[0]);
        }
        self.restore_rank_cache_rows(row_states);
        self.ranks[0].lm_head.forward(&h)
    }
}

impl TensorParallelGemma3Model {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let cache_key = Self::cache_key(caches);
        let mut rank_caches = self.rank_caches_for_key(cache_key, caches);
        let mut h = if let Some(embeddings) = input_embeddings {
            let h = mlxcel_core::copy(embeddings);
            mlxcel_core::multiply_scalar(&h, (self.ranks[0].hidden_size as f32).sqrt())
        } else {
            self.ranks[0].get_embed_tokens(input_ids)
        };
        let seq_len = mlxcel_core::array_shape(input_ids)[1];

        let (global_mask, sliding_mask) =
            gemma3_masks(mask, seq_len, &h, &rank_caches[0], &self.ranks[0]);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let layer_mask = gemma3_layer_mask(
                layer_idx,
                self.ranks[0].sliding_window_pattern,
                global_mask.as_deref(),
                sliding_mask.as_deref(),
            );
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        gemma3_cache_interface(&mut caches[layer_idx]),
                        layer_mask,
                    )
                })
                .collect();
            let attn_out = reduce_sum_f32(attn_parts);
            let post_attn = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&attn_out);
            h = mlxcel_core::compiled_clip_residual(&h, &post_attn);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .pre_feedforward_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = reduce_sum_f32(ffn_parts);
            let post_ff = self.ranks[0].layers[layer_idx]
                .post_feedforward_layernorm
                .forward(&ff_out);
            h = mlxcel_core::compiled_clip_residual(&h, &post_ff);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        Self::sync_external_offsets(caches, &rank_caches[0]);
        self.ranks[0].lm_head.forward(&h)
    }
}

impl LanguageModel for TensorParallelGemma3Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers_per_rank)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        vec![0, 1, 106]
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
    }

    fn release_sequence_state(&self, caches: &mut [KVCache]) {
        self.rank_caches
            .borrow_mut()
            .remove(&Self::cache_key(caches));
        for cache in caches.iter_mut() {
            cache.offset = 0;
        }
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches)
        })
    }
}

pub struct TensorParallelGemma4Model {
    ranks: Vec<crate::models::Gemma4Model>,
    full_attention_layers: Vec<Option<crate::models::gemma4::Attention>>,
    full_expert_layers: Vec<Option<crate::models::gemma4::Experts>>,
    fallback_loaded_model: Option<Box<crate::LoadedModel>>,
    rank_caches: RefCell<HashMap<usize, Vec<Vec<crate::models::gemma4::Cache>>>>,
    num_layers_per_rank: usize,
}

impl TensorParallelGemma4Model {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Gemma4,
            "tensor-parallel Gemma4 runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: crate::models::gemma4::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse gemma4 config")?;
        args.validate_text_config()
            .map_err(anyhow::Error::msg)
            .context("failed to parse gemma4 config")?;
        let config_value: serde_json::Value =
            serde_json::from_str(&config_str).context("failed to parse gemma4 config value")?;
        let text_config = args.text_args();
        if gemma4_requires_loaded_model_fallback(&text_config, &support.summary.plan) {
            let (fallback_loaded_model, _) = crate::load_model(model_dir)?;
            return Ok(Self {
                ranks: Vec::new(),
                full_attention_layers: Vec::new(),
                full_expert_layers: Vec::new(),
                fallback_loaded_model: Some(Box::new(fallback_loaded_model)),
                rank_caches: RefCell::new(HashMap::new()),
                num_layers_per_rank: text_config.num_hidden_layers,
            });
        }
        let is_quantized = config_value.get("quantization").is_some()
            || config_value
                .get("text_config")
                .and_then(|text| text.get("quantization"))
                .is_some();
        let mut weights = if is_quantized {
            let (weights, _backing) = models::load_gemma4_text_weights_with_backing(model_dir)
                .map_err(anyhow::Error::msg)?;
            weights
        } else {
            models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?
        };
        // Strip k_proj/v_proj/k_norm entries for KV-shared layers.  The
        // quantized branch uses load_gemma4_text_weights_with_backing which
        // does not apply the strip internally, so we must do it here on all
        // paths before sharding the weight map.
        crate::models::strip_gemma4_kv_shared_weights(&mut weights, &config_value);
        models::sanitize_tied_embeddings(&mut weights, &config_value);
        models::annotate_dense_fp4_execution(&mut weights, Some(&config_value), Some(model_dir))
            .map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::gemma4::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let text_config = args.text_args();
        let use_full_attention_fallback = text_config.num_key_value_heads == 1 && plan.tp_size > 1;
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_gemma4_weight_map(weights, plan, rank, args)?;
            let rank_args = local_gemma4_args(args, plan)?;
            let rank_model = crate::models::Gemma4Model::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }
        let full_attention_layers = (0..text_config.num_hidden_layers)
            .map(|layer_idx| {
                if use_full_attention_fallback
                    || text_config.layer_types[layer_idx].as_str() == "full_attention"
                {
                    crate::models::gemma4::Attention::from_weights(
                        weights,
                        &text_config,
                        layer_idx,
                        &format!("language_model.model.layers.{layer_idx}.self_attn"),
                    )
                    .map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(anyhow::Error::msg)?;
        let full_expert_layers = (0..text_config.num_hidden_layers)
            .map(|layer_idx| {
                if text_config.enable_moe_block {
                    crate::models::gemma4::Experts::from_weights(
                        weights,
                        &text_config,
                        &format!("language_model.model.layers.{layer_idx}.experts"),
                    )
                    .map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(anyhow::Error::msg)?;

        Ok(Self {
            ranks,
            full_attention_layers,
            full_expert_layers,
            fallback_loaded_model: None,
            rank_caches: RefCell::new(HashMap::new()),
            num_layers_per_rank: text_config.num_hidden_layers,
        })
    }

    fn fresh_rank_caches(&self) -> Vec<Vec<crate::models::gemma4::Cache>> {
        if self.fallback_loaded_model.is_some() {
            Vec::new()
        } else {
            self.ranks
                .iter()
                .map(crate::models::Gemma4Model::make_caches)
                .collect()
        }
    }

    fn cache_key(caches: &[KVCache]) -> usize {
        caches.as_ptr() as usize
    }

    fn sequence_needs_reset(
        external_caches: &[KVCache],
        rank_caches: &[Vec<crate::models::gemma4::Cache>],
    ) -> bool {
        external_caches.iter().all(|cache| cache.offset == 0)
            && rank_caches
                .iter()
                .flatten()
                .any(|cache| gemma4_cache_offset_ref(cache) > 0)
    }

    fn sync_external_offsets(
        external_caches: &mut [KVCache],
        rank_caches: &[crate::models::gemma4::Cache],
    ) {
        for (external, internal) in external_caches.iter_mut().zip(rank_caches.iter()) {
            external.offset = gemma4_cache_offset_ref(internal);
        }
    }

    fn rank_caches_for_key<'a>(
        &'a self,
        cache_key: usize,
        external_caches: &[KVCache],
    ) -> std::cell::RefMut<'a, Vec<Vec<crate::models::gemma4::Cache>>> {
        let needs_reset = {
            let cache_sets = self.rank_caches.borrow();
            cache_sets
                .get(&cache_key)
                .is_some_and(|rank_caches| Self::sequence_needs_reset(external_caches, rank_caches))
        };

        let mut cache_sets = self.rank_caches.borrow_mut();
        if needs_reset || !cache_sets.contains_key(&cache_key) {
            cache_sets.insert(cache_key, self.fresh_rank_caches());
        }
        std::cell::RefMut::map(cache_sets, |cache_sets| {
            cache_sets
                .get_mut(&cache_key)
                .expect("gemma4 sequence cache entry must exist")
        })
    }

    /// `last_pos = Some(p)` slices the hidden state to row `p` before the final
    /// norm, the tied head and the logit softcap, so a prefill projects one
    /// row through the vocabulary (#3074).
    fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        if let Some(model) = self.fallback_loaded_model.as_ref() {
            return match (input_embeddings, last_pos) {
                (Some(embeddings), Some(pos)) => {
                    LanguageModel::forward_last_logits_with_embeddings_and_sequence_id(
                        model.as_ref(),
                        input_ids,
                        Some(embeddings),
                        None,
                        caches,
                        mask,
                        pos,
                    )
                }
                (Some(embeddings), None) => LanguageModel::forward_with_embeddings(
                    model.as_ref(),
                    input_ids,
                    Some(embeddings),
                    caches,
                    mask,
                ),
                (None, Some(pos)) => {
                    LanguageModel::forward_last_logits(model.as_ref(), input_ids, caches, mask, pos)
                }
                (None, None) => LanguageModel::forward(model.as_ref(), input_ids, caches, mask),
            };
        }
        let cache_key = Self::cache_key(caches);
        let mut rank_caches = self.rank_caches_for_key(cache_key, caches);

        // Invariant: callers that supply `input_embeddings` (e.g. a future
        // TP-capable Gemma4 VLM path) are responsible for applying
        // `sqrt(hidden_size)` to the text portion of the embeddings *before*
        // merging vision/audio features. Applying the scale here would
        // double-scale text tokens and incorrectly scale image/audio features
        // that are already in the language-model embedding space.
        // See `Gemma4VLModel::get_input_embeddings_with_audio` in
        // `src/vision/gemma4_vl.rs` and for the non-TP
        // equivalent fix.
        let text_config = &self.ranks[0].text_model.config;
        let mut h = match input_embeddings {
            Some(embeddings) => {
                // Caller has already applied embed_scale to text portion of
                // the embeddings; image/audio features must NOT be scaled again.
                mlxcel_core::copy(embeddings)
            }
            None => {
                let h = self.ranks[0].text_model.embed_tokens.forward(input_ids);
                mlxcel_core::multiply_scalar(&h, (text_config.hidden_size as f32).sqrt())
            }
        };
        let shape = mlxcel_core::array_shape(&h);
        let batch = shape[0];
        let seq_len = shape[1];

        let per_layer_inputs = if text_config.hidden_size_per_layer_input > 0 {
            let raw_inputs = self.ranks[0].text_model.get_per_layer_inputs(input_ids);
            Some(
                self.ranks[0]
                    .text_model
                    .project_per_layer_inputs(&h, Some(&raw_inputs)),
            )
        } else {
            None
        };

        let (global_mask, sliding_mask) =
            gemma4_masks(mask, seq_len, &mut rank_caches[0], text_config);
        let n_layers = self.num_layers_per_rank;
        let mut shared_kv_store: Vec<
            HashMap<usize, (UniquePtr<MlxArray>, UniquePtr<MlxArray>, i32)>,
        > = (0..self.ranks.len()).map(|_| HashMap::new()).collect();

        for layer_idx in 0..n_layers {
            let layer0 = &self.ranks[0].text_model.layers[layer_idx];
            let residual = mlxcel_core::copy(&h);
            let attn_norm = layer0.input_layernorm.forward(&h);
            let layer_mask = match layer0.layer_type.as_str() {
                "full_attention" => global_mask.as_deref(),
                _ => sliding_mask.as_deref(),
            };
            let attn_out = if let Some(full_attn) = self.full_attention_layers[layer_idx].as_ref() {
                let cache = gemma4_cache_interface(&mut rank_caches[0][layer_idx]);
                let mut shared_kv = None;
                if full_attn.is_kv_shared_layer
                    && let Some(ref_idx) = full_attn.kv_shared_layer_index
                    && let Some((keys, values, ref_offset)) = shared_kv_store[0].get(&ref_idx)
                {
                    cache.set_offset(*ref_offset);
                    shared_kv = Some((keys.as_ref().unwrap(), values.as_ref().unwrap()));
                }
                let pre_offset = cache.offset();
                let (attn_out, stored_kv) =
                    full_attn.forward(&attn_norm, layer_mask, cache, shared_kv, None, None);
                if let Some((keys, values)) = stored_kv {
                    shared_kv_store[0].insert(layer_idx, (keys, values, pre_offset));
                }
                attn_out
            } else {
                let attn_parts: Vec<_> = self
                    .ranks
                    .iter()
                    .zip(rank_caches.iter_mut())
                    .zip(shared_kv_store.iter_mut())
                    .map(|((rank, caches), shared_store)| {
                        let cache = gemma4_cache_interface(&mut caches[layer_idx]);
                        let mut shared_kv = None;
                        if rank.text_model.layers[layer_idx]
                            .self_attn
                            .is_kv_shared_layer
                            && let Some(ref_idx) = rank.text_model.layers[layer_idx]
                                .self_attn
                                .kv_shared_layer_index
                            && let Some((keys, values, ref_offset)) = shared_store.get(&ref_idx)
                        {
                            cache.set_offset(*ref_offset);
                            shared_kv = Some((keys.as_ref().unwrap(), values.as_ref().unwrap()));
                        }
                        let pre_offset = cache.offset();
                        let (attn_out, stored_kv) = rank.text_model.layers[layer_idx]
                            .self_attn
                            .forward(&attn_norm, layer_mask, cache, shared_kv, None, None);
                        if let Some((keys, values)) = stored_kv {
                            shared_store.insert(layer_idx, (keys, values, pre_offset));
                        }
                        attn_out
                    })
                    .collect();
                reduce_sum_f32(attn_parts)
            };
            let post_attn = layer0.post_attention_layernorm.forward(&attn_out);
            h = mlxcel_core::add(&residual, &post_attn);

            let residual = mlxcel_core::copy(&h);
            let ff = if let Some(router) = layer0.router.as_ref()
                && layer0.experts.is_some()
            {
                let dense_norm = layer0.pre_feedforward_layernorm.forward(&h);
                let dense_parts: Vec<_> = self
                    .ranks
                    .iter()
                    .map(|rank| rank.text_model.layers[layer_idx].mlp.forward(&dense_norm))
                    .collect();
                let dense = reduce_sum_f32(dense_parts);
                let dense = layer0
                    .post_feedforward_layernorm_1
                    .as_ref()
                    .expect("Gemma4 TP missing post_feedforward_layernorm_1")
                    .forward(&dense);

                let (top_k_indices, top_k_weights) = router.forward(&h);
                let routed_norm = layer0
                    .pre_feedforward_layernorm_2
                    .as_ref()
                    .expect("Gemma4 TP missing pre_feedforward_layernorm_2")
                    .forward(&h);
                let routed = self.full_expert_layers[layer_idx]
                    .as_ref()
                    .expect("Gemma4 TP missing full experts")
                    .forward(&routed_norm, &top_k_indices, &top_k_weights);
                let routed = layer0
                    .post_feedforward_layernorm_2
                    .as_ref()
                    .expect("Gemma4 TP missing post_feedforward_layernorm_2")
                    .forward(&routed);
                mlxcel_core::add(&dense, &routed)
            } else {
                let ff_norm = layer0.pre_feedforward_layernorm.forward(&h);
                let ff_parts: Vec<_> = self
                    .ranks
                    .iter()
                    .map(|rank| rank.text_model.layers[layer_idx].mlp.forward(&ff_norm))
                    .collect();
                reduce_sum_f32(ff_parts)
            };
            let ff = layer0.post_feedforward_layernorm.forward(&ff);
            h = mlxcel_core::add(&residual, &ff);

            if let Some(inputs) = per_layer_inputs.as_ref()
                && let (Some(gate_proj), Some(proj), Some(post_norm)) = (
                    layer0.per_layer_input_gate.as_ref(),
                    layer0.per_layer_projection.as_ref(),
                    layer0.post_per_layer_input_norm.as_ref(),
                )
            {
                let residual = mlxcel_core::copy(&h);
                let layer_input = crate::models::gemma4::slice_layer_input(
                    inputs,
                    layer_idx as i32,
                    batch,
                    seq_len,
                    text_config.hidden_size_per_layer_input as i32,
                );
                // Same tanh GeGLU kernel as the single-host fallback in
                // `gemma4.rs` (the per-layer gate is `gelu_pytorch_tanh`);
                // this TP copy computed erf before #2548.
                let gate = gate_proj.forward(&h);
                let gate = mlxcel_core::compiled_geglu_approx_activation(&gate, &layer_input);
                let gate = proj.forward(&gate);
                let gate = post_norm.forward(&gate);
                h = mlxcel_core::add(&residual, &gate);
            }

            h = mlxcel_core::multiply(&h, &layer0.layer_scalar);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].text_model.norm.forward(&h);
        Self::sync_external_offsets(caches, &rank_caches[0]);
        let mut logits = self.ranks[0].text_model.embed_tokens.as_linear(&h);
        if let Some(cap) = self.ranks[0].config.final_logit_softcapping {
            logits = mlxcel_core::compiled_softcap(&logits, cap);
        }
        logits
    }
}

impl LanguageModel for TensorParallelGemma4Model {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        if let Some(model) = self.fallback_loaded_model.as_ref() {
            LanguageModel::embed_tokens(model.as_ref(), input_ids)
        } else {
            Some(self.ranks[0].text_model.embed_tokens.forward(input_ids))
        }
    }

    fn make_caches(&self) -> Vec<KVCache> {
        if let Some(model) = self.fallback_loaded_model.as_ref() {
            LanguageModel::make_caches(model.as_ref())
        } else {
            (0..self.num_layers_per_rank)
                .map(|_| KVCache::new())
                .collect()
        }
    }

    fn num_layers(&self) -> usize {
        if let Some(model) = self.fallback_loaded_model.as_ref() {
            LanguageModel::num_layers(model.as_ref())
        } else {
            self.num_layers_per_rank
        }
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        if let Some(model) = self.fallback_loaded_model.as_ref() {
            LanguageModel::eos_token_ids(model.as_ref())
        } else {
            self.ranks[0].eos_token_ids.clone()
        }
    }

    fn supports_batching(&self) -> bool {
        // Only the rank-sharded runtime implements this wrapper's batch path;
        // the loaded-model fallback remains single-row (epic #2574 class D).
        self.fallback_loaded_model.is_none()
    }

    fn supports_batched_prefill(&self) -> bool {
        false
    }

    fn release_sequence_state(&self, caches: &mut [KVCache]) {
        self.rank_caches
            .borrow_mut()
            .remove(&Self::cache_key(caches));
        for cache in caches.iter_mut() {
            cache.offset = 0;
        }
    }
}

impl TensorParallelQwen3Model {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut rank_caches = split_rank_caches(caches, self.num_layers_per_rank, self.ranks.len())
            .expect("tensor-parallel caches must match num_layers");
        let mut h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.ranks[0].embed_tokens.forward(input_ids),
        };

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        &mut caches[layer_idx],
                        mask,
                    )
                })
                .collect();
            let attn_out = reduce_sum_f32(attn_parts);
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = reduce_sum_f32(ffn_parts);
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl LanguageModel for TensorParallelQwen3Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].get_embed_tokens(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank * self.ranks.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.ranks[0].eos_token_ids()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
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

/// Tensor-parallel Qwen3 MoE (`qwen3_moe`, #2405).
///
/// Attention and any dense MLP layer are sharded as in the `Qwen3` kind. The
/// sparse MoE layers use within-expert sharding
/// ([`super::MoEParallelMode::WithinExpertSharding`]): every rank holds every
/// expert, with `gate_proj`/`up_proj` split along the expert intermediate
/// dimension and `down_proj` along its input, and the router replicated. Each
/// rank therefore runs the same router and picks the same top-k experts, its
/// `SparseMoeBlock` applies the routing weights to its partial expert outputs
/// and casts the weighted sum back to the activation dtype
/// (`moe_weighted_sum`), and the partial sums are reduced once per MoE layer,
/// the placement of mlx-lm's `all_sum` in `qwen3_moe.Model.shard`. Expert
/// parallelism (whole experts per rank) would need token all-to-all dispatch,
/// which this runtime does not have, so `--tp-moe-mode` does not change it.
///
/// Every reduction is accumulated in float32 and returned in the activation
/// dtype ([`reduce_sum`]), so the residual stream keeps the dtype the
/// single-rank model carries.
pub struct TensorParallelQwen3MoeModel {
    ranks: Vec<crate::models::Qwen3MoeModel>,
    num_layers_per_rank: usize,
}

impl TensorParallelQwen3MoeModel {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Qwen3Moe,
            "tensor-parallel Qwen3 MoE runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let mut args: crate::models::qwen3_moe::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse qwen3_moe config")?;
        args.set_checkpoint_label(model_dir);
        // Refuse an unshardable geometry before the expert weights are read.
        local_qwen3_moe_args(&args, &support.summary.plan)?;
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::qwen3_moe::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let rank_args = local_qwen3_moe_args(args, plan)?;
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_qwen3_moe_weight_map(weights, plan, rank, args)?;
            let rank_model = crate::models::Qwen3MoeModel::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn final_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.ranks[0].lm_head {
            lm_head.forward(hidden)
        } else {
            self.ranks[0].embed_tokens.as_linear(hidden)
        }
    }

    /// One MLP step: every rank runs its dense-MLP shard or its
    /// `SparseMoeBlock` (replicated router, expert shard, weighted sum in the
    /// activation dtype) and the partial outputs are reduced once.
    fn mlp_out(&self, layer_idx: usize, ffn_norm: &MlxArray) -> UniquePtr<MlxArray> {
        let parts: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| rank.layers[layer_idx].mlp.forward(ffn_norm))
            .collect();
        reduce_sum(parts)
    }

    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head (#3074). `None` keeps the full
    /// `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut rank_caches = split_rank_caches(caches, self.num_layers_per_rank, self.ranks.len())
            .expect("tensor-parallel caches must match num_layers");
        let mut h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.ranks[0].embed_tokens.forward(input_ids),
        };

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        &mut caches[layer_idx],
                        mask,
                    )
                })
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum(attn_parts));

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            h = mlxcel_core::add(&h, &self.mlp_out(layer_idx, &ffn_norm));
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_rank_caches = split_batched_rank_caches(
            batch_caches,
            self.num_layers_per_rank,
            self.ranks.len(),
            "tensor-parallel Qwen3 MoE",
        );
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut KVCache> = row_rank_caches
                        .iter_mut()
                        .map(|row| &mut row[rank_idx][layer_idx])
                        .collect();
                    let (q, k, v) = rank.layers[layer_idx]
                        .self_attn
                        .qkv_proj
                        .forward(&attn_norm);
                    let seq_len = mlxcel_core::array_shape(&q)[1];
                    let context = format!("tensor-parallel Qwen3 MoE rank {rank_idx}");
                    let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
                        &caches, seq_len, 0, &context, layer_idx,
                    );
                    let hidden = mlxcel_core::batched_decode::forward_split_attention(
                        &rank.layers[layer_idx].self_attn,
                        &q,
                        &k,
                        &v,
                        &mut caches,
                        &metadata,
                        mask,
                    );
                    rank.layers[layer_idx].self_attn.o_proj.forward(&hidden)
                })
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum(attn_parts));

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            h = mlxcel_core::add(&h, &self.mlp_out(layer_idx, &ffn_norm));
        }

        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl LanguageModel for TensorParallelQwen3MoeModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank * self.ranks.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        LanguageModel::eos_token_ids(&self.ranks[0])
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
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

impl TensorParallelQwen35Model {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let cache_key = Self::cache_key(caches);
        let mut rank_caches = self.rank_caches_for_key(cache_key, caches);
        let mut h = match input_embeddings {
            Some(embeddings) => mlxcel_core::copy(embeddings),
            None => self.ranks[0].embed_tokens.forward(input_ids),
        };
        let seq_len = mlxcel_core::array_shape(&h)[1];
        let fa_idx = self.ranks[0].config.full_attention_interval - 1;
        // The single-process model's prefill mask (`Qwen35Model`): MLX's
        // causal mode where a single row allows it and MLX fuses it, else
        // the shared array (#3051, #3072). Every rank has rank 0's sharded
        // geometry.
        let fa_mask = if seq_len > 1 {
            let offset = if fa_idx < rank_caches[0].len() {
                qwen3_next_cache_offset_ref(&rank_caches[0][fa_idx])
            } else {
                0
            };
            crate::models::qwen3_5::full_attention_geometry(&self.ranks[0].layers).and_then(
                |attention| {
                    let shape = mlxcel_core::array_shape(&h);
                    let dtype = mlxcel_core::array_dtype(&h);
                    mlxcel_core::utils::prefill_causal_mask(
                        seq_len, offset, shape[0], attention, dtype,
                    )
                },
            )
        } else {
            None
        };

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    match (&rank.layers[layer_idx].attention, &mut caches[layer_idx]) {
                        (
                            crate::models::qwen3_5::Qwen35AttentionVariant::Linear(attn),
                            crate::models::qwen3_next::Qwen3NextCache::Linear(cache),
                        ) => attn.forward_hidden_tp(&attn_norm, mask, Some(cache)),
                        (
                            crate::models::qwen3_5::Qwen35AttentionVariant::FullAttention(attn),
                            crate::models::qwen3_next::Qwen3NextCache::Attention(cache),
                        ) => attn.forward_hidden_with_position_ids(
                            &attn_norm,
                            cache,
                            fa_mask.as_deref(),
                            None,
                        ),
                        _ => unreachable!("Qwen3.5 tensor-parallel cache/layout mismatch"),
                    }
                })
                .collect();
            let attn_out = if self.ranks[0].layers[layer_idx].is_linear {
                let full_hidden = concat_last_dim(attn_parts);
                self.full_linear_out_projs[layer_idx]
                    .as_ref()
                    .expect("missing Qwen3.5 linear out_proj")
                    .forward(&full_hidden)
            } else {
                let full_hidden = concat_last_dim(attn_parts);
                self.full_attention_out_projs[layer_idx]
                    .as_ref()
                    .expect("missing Qwen3.5 attention o_proj")
                    .forward(&full_hidden)
            };
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| match &rank.layers[layer_idx].mlp {
                    crate::models::qwen3_5::Qwen35MLPVariant::Dense(mlp) => {
                        mlp.forward_hidden(&ffn_norm)
                    }
                    crate::models::qwen3_5::Qwen35MLPVariant::MoE(_) => {
                        unreachable!("dense Qwen3.5 tensor parallel runtime loaded MoE layer")
                    }
                })
                .collect();
            let ff_hidden = concat_last_dim(ffn_parts);
            let ff_out = self.full_mlp_down_projs[layer_idx].forward(&ff_hidden);
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        Self::sync_external_offsets(caches, &rank_caches[0]);
        self.final_logits(&h)
    }
}

impl LanguageModel for TensorParallelQwen35Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, None)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, None, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, input_embeddings, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers_per_rank)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.ranks[0].eos_token_ids()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
    }

    fn release_sequence_state(&self, caches: &mut [KVCache]) {
        self.rank_caches
            .borrow_mut()
            .remove(&Self::cache_key(caches));
        for cache in caches.iter_mut() {
            cache.offset = 0;
        }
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

pub struct TensorParallelErnie45Model {
    ranks: Vec<crate::models::Ernie45Model>,
    num_layers_per_rank: usize,
}

impl TensorParallelErnie45Model {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::Ernie45,
            "tensor-parallel Ernie45 runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: crate::models::ernie4_5::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse ernie4_5 config")?;
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::ernie4_5::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_ernie45_weight_map(weights, plan, rank, args)?;
            let rank_args = local_ernie45_args(args, plan)?;
            let rank_model = crate::models::Ernie45Model::from_weights(&rank_weights, &rank_args)
                .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn final_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.ranks[0].lm_head {
            lm_head.forward(hidden)
        } else {
            self.ranks[0].embed_tokens.as_linear(hidden)
        }
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_rank_caches = split_batched_rank_caches(
            batch_caches,
            self.num_layers_per_rank,
            self.ranks.len(),
            "tensor-parallel Ernie 4.5",
        );
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut KVCache> = row_rank_caches
                        .iter_mut()
                        .map(|row| &mut row[rank_idx][layer_idx])
                        .collect();
                    let attn = &rank.layers[layer_idx].self_attn;
                    let q = attn.q_proj.forward(&attn_norm);
                    let k = attn.k_proj.forward(&attn_norm);
                    let v = attn.v_proj.forward(&attn_norm);
                    let seq_len = mlxcel_core::array_shape(&q)[1];
                    let context = format!("tensor-parallel Ernie 4.5 rank {rank_idx}");
                    let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
                        &caches, seq_len, 0, &context, layer_idx,
                    );
                    let hidden = mlxcel_core::batched_decode::forward_split_attention(
                        attn,
                        &q,
                        &k,
                        &v,
                        &mut caches,
                        &metadata,
                        mask,
                    );
                    attn.o_proj.forward(&hidden)
                })
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(attn_parts));

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(ffn_parts));
        }

        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl TensorParallelErnie45Model {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut rank_caches = split_rank_caches(caches, self.num_layers_per_rank, self.ranks.len())
            .expect("tensor-parallel caches must match num_layers");
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        &mut caches[layer_idx],
                        mask,
                        layer_idx,
                    )
                })
                .collect();
            let attn_out = reduce_sum_f32(attn_parts);
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = reduce_sum_f32(ffn_parts);
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl LanguageModel for TensorParallelErnie45Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank * self.ranks.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.ranks[0].eos_token_ids()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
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

pub struct TensorParallelHunyuanV1DenseModel {
    ranks: Vec<crate::models::HunyuanV1DenseModel>,
    num_layers_per_rank: usize,
}

impl TensorParallelHunyuanV1DenseModel {
    pub fn from_model_dir(model_dir: &Path, shard_config: ShardConfig) -> Result<Self> {
        let support = validate_supported_runtime(model_dir, shard_config, None)?;
        ensure!(
            support.kind == TensorParallelRuntimeKind::HunyuanV1Dense,
            "tensor-parallel Hunyuan v1 dense runtime cannot load {:?}",
            support.summary.model_type
        );
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .with_context(|| format!("failed to read {}", config_path.display()))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: crate::models::hunyuan_v1_dense::ModelArgs =
            serde_json::from_str(&config_str).context("failed to parse hunyuan_v1_dense config")?;
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        Self::from_full_weights(&args, &weights, &support.summary.plan)
    }

    fn from_full_weights(
        args: &crate::models::hunyuan_v1_dense::ModelArgs,
        weights: &WeightMap,
        plan: &ModelShardPlan,
    ) -> Result<Self> {
        let mut ranks = Vec::with_capacity(plan.tp_size);
        for rank in 0..plan.tp_size {
            let rank_weights = shard_weight_map(weights, plan, rank)?;
            let rank_args = local_hunyuan_v1_dense_args(args, plan)?;
            let rank_model =
                crate::models::HunyuanV1DenseModel::from_weights(&rank_weights, &rank_args)
                    .map_err(anyhow::Error::msg)?;
            ranks.push(rank_model);
        }

        Ok(Self {
            ranks,
            num_layers_per_rank: args.num_hidden_layers,
        })
    }

    fn final_logits(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        if let Some(ref lm_head) = self.ranks[0].lm_head {
            lm_head.forward(hidden)
        } else {
            self.ranks[0].embed_tokens.as_linear(hidden)
        }
    }

    fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut row_rank_caches = split_batched_rank_caches(
            batch_caches,
            self.num_layers_per_rank,
            self.ranks.len(),
            "tensor-parallel Hunyuan v1 dense",
        );
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .enumerate()
                .map(|(rank_idx, rank)| {
                    let mut caches: Vec<&mut KVCache> = row_rank_caches
                        .iter_mut()
                        .map(|row| &mut row[rank_idx][layer_idx])
                        .collect();
                    let attn = &rank.layers[layer_idx].self_attn;
                    let q = attn.q_proj.forward(&attn_norm);
                    let k = attn.k_proj.forward(&attn_norm);
                    let v = attn.v_proj.forward(&attn_norm);
                    let seq_len = mlxcel_core::array_shape(&q)[1];
                    let context = format!("tensor-parallel Hunyuan v1 dense rank {rank_idx}");
                    let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
                        &caches, seq_len, 0, &context, layer_idx,
                    );
                    let hidden = mlxcel_core::batched_decode::forward_split_attention(
                        attn,
                        &q,
                        &k,
                        &v,
                        &mut caches,
                        &metadata,
                        mask,
                    );
                    attn.o_proj.forward(&hidden)
                })
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(attn_parts));

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            h = mlxcel_core::add(&h, &reduce_sum_f32(ffn_parts));
        }

        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl TensorParallelHunyuanV1DenseModel {
    /// Forward pass shared by `forward` and the last-row prefill entry points.
    ///
    /// `last_pos = Some(p)` slices the hidden state to row `p` before the
    /// final norm and LM head, so a prefill projects one row through the
    /// vocabulary instead of every prompt position (#3074). `None` keeps the
    /// full `[batch, seq, vocab]` output.
    fn forward_rows(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let mut rank_caches = split_rank_caches(caches, self.num_layers_per_rank, self.ranks.len())
            .expect("tensor-parallel caches must match num_layers");
        let mut h = self.ranks[0].embed_tokens.forward(input_ids);

        for layer_idx in 0..self.num_layers_per_rank {
            let attn_norm = self.ranks[0].layers[layer_idx].input_layernorm.forward(&h);
            let attn_parts: Vec<_> = self
                .ranks
                .iter()
                .zip(rank_caches.iter_mut())
                .map(|(rank, caches)| {
                    rank.layers[layer_idx].self_attn.forward(
                        &attn_norm,
                        &mut caches[layer_idx],
                        mask,
                    )
                })
                .collect();
            let attn_out = reduce_sum_f32(attn_parts);
            h = mlxcel_core::add(&h, &attn_out);

            let ffn_norm = self.ranks[0].layers[layer_idx]
                .post_attention_layernorm
                .forward(&h);
            let ffn_parts: Vec<_> = self
                .ranks
                .iter()
                .map(|rank| rank.layers[layer_idx].mlp.forward(&ffn_norm))
                .collect();
            let ff_out = reduce_sum_f32(ffn_parts);
            h = mlxcel_core::add(&h, &ff_out);
        }

        let h = select_last_row(h, last_pos);
        let h = self.ranks[0].norm.forward(&h);
        self.final_logits(&h)
    }
}

impl LanguageModel for TensorParallelHunyuanV1DenseModel {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, None)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, Some(last_pos))
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_rows(input_ids, caches, mask, Some(last_pos))
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.ranks[0].embed_tokens.forward(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        (0..self.num_layers()).map(|_| KVCache::new()).collect()
    }

    fn num_layers(&self) -> usize {
        self.num_layers_per_rank * self.ranks.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.ranks[0].eos_token_ids()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_batched_prefill(&self) -> bool {
        false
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

pub fn validate_supported_runtime(
    model_path: &Path,
    shard_config: ShardConfig,
    adapter_path: Option<&Path>,
) -> Result<TensorParallelRuntimeSupport> {
    let summary = resolve_model_shard_plan(model_path, shard_config)?;
    let kind = runtime_kind_for(&summary);

    if summary.shard_config.tp_size == 1 {
        return Ok(TensorParallelRuntimeSupport {
            kind: kind.unwrap_or(TensorParallelRuntimeKind::LlamaStyle),
            summary,
            force_no_batch: false,
        });
    }

    if adapter_path.is_some() {
        bail!("tensor-parallel runtime does not support LoRA adapters yet");
    }

    if summary.model_type == ModelType::MuseGlimmerVLM {
        bail!("Muse Glimmer VLM does not support tensor-parallel inference yet");
    }

    ensure!(
        summary.shard_config.embedding_mode == EmbeddingMode::Replicated,
        "tensor-parallel runtime currently requires --tp-embedding-mode replicated"
    );
    ensure!(
        summary.shard_config.lm_head_mode == EmbeddingMode::Replicated,
        "tensor-parallel runtime currently requires --tp-lm-head-mode replicated"
    );
    let kind = kind.ok_or_else(|| {
        anyhow::anyhow!(
            "tensor-parallel runtime currently supports only dense Llama/Qwen2/Qwen3/Qwen3.5/Gemma3/Gemma4/ERNIE/Hunyuan and Qwen3 MoE models, got {:?} ({})",
            summary.model_type,
            summary.architecture
        )
    })?;

    let force_no_batch = !runtime_supports_server_batching(kind)
        || gemma4_force_no_batch(model_path, kind, &summary)?;
    Ok(TensorParallelRuntimeSupport {
        kind,
        summary,
        force_no_batch,
    })
}

fn runtime_supports_server_batching(kind: TensorParallelRuntimeKind) -> bool {
    matches!(
        kind,
        TensorParallelRuntimeKind::LlamaStyle
            | TensorParallelRuntimeKind::Qwen3
            | TensorParallelRuntimeKind::Qwen3Moe
            | TensorParallelRuntimeKind::Qwen35
            | TensorParallelRuntimeKind::Gemma3
            | TensorParallelRuntimeKind::Gemma4
            | TensorParallelRuntimeKind::Ernie45
            | TensorParallelRuntimeKind::HunyuanV1Dense
    )
}

fn gemma4_force_no_batch(
    model_path: &Path,
    kind: TensorParallelRuntimeKind,
    summary: &TensorParallelPlanSummary,
) -> Result<bool> {
    if kind != TensorParallelRuntimeKind::Gemma4 {
        return Ok(false);
    }
    let config_path = model_path.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let config_str = crate::models::sanitize_config_json(&config_str);
    let Ok(config_json) = serde_json::from_str::<serde_json::Value>(&config_str) else {
        return Ok(false);
    };
    let text_config_value = config_json
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| config_json.clone());
    let Ok(mut text_config) =
        serde_json::from_value::<crate::models::gemma4::TextConfig>(text_config_value)
    else {
        return Ok(false);
    };
    text_config
        .apply_per_layer_config()
        .map_err(anyhow::Error::msg)
        .context("failed to parse gemma4 config")?;
    Ok(gemma4_requires_loaded_model_fallback(
        &text_config,
        &summary.plan,
    ))
}

fn local_llama_args(
    args: &crate::models::llama3::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::llama3::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );

    let num_kv_heads = args.num_kv_heads();
    ensure!(
        num_kv_heads >= plan.tp_size && num_kv_heads.is_multiple_of(plan.tp_size),
        "num_key_value_heads ({num_kv_heads}) must be divisible by tp_size ({}) for the current tensor-parallel runtime",
        plan.tp_size
    );
    ensure!(
        !args.attention_bias && !args.mlp_bias,
        "tensor-parallel runtime currently supports bias-free dense llama models only"
    );

    let mut local = args.clone();
    local.head_dim = Some(args.head_dim());
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads = Some(num_kv_heads / plan.tp_size);
    local.intermediate_size /= plan.tp_size;
    // TP ranks load a replicated lm_head copy even for tied-embedding checkpoints.
    // `load_text_weights()` guarantees `lm_head.*` exists by copying from
    // `model.embed_tokens.*` when the original checkpoint ties embeddings.
    local.tie_word_embeddings = false;
    Ok(local)
}

fn local_qwen3_args(
    args: &crate::models::qwen3::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::qwen3::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );
    ensure!(
        args.num_key_value_heads >= plan.tp_size
            && args.num_key_value_heads.is_multiple_of(plan.tp_size),
        "num_key_value_heads ({}) must be divisible by tp_size ({}) for the current tensor-parallel runtime",
        args.num_key_value_heads,
        plan.tp_size
    );

    let mut local = args.clone();
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads /= plan.tp_size;
    local.intermediate_size /= plan.tp_size;
    Ok(local)
}

/// The quantization group size of a quantized Qwen3 MoE checkpoint, `None`
/// for an unquantized one.
fn qwen3_moe_quant_group_size(args: &crate::models::qwen3_moe::ModelArgs) -> Option<usize> {
    args.is_quantized()
        .then(|| usize::try_from(args.group_size()).unwrap_or(0))
}

/// Refuse a sharded MLP width whose per-rank slice does not start on a
/// quantization group boundary: the row-parallel `down_proj` keeps one scale
/// and bias per `group_size` input columns, so its `.scales`/`.biases` can
/// only be split between ranks on whole groups.
fn ensure_qwen3_moe_group_aligned(
    field: &str,
    size: usize,
    tp_size: usize,
    group_size: Option<usize>,
) -> Result<()> {
    ensure!(
        size.is_multiple_of(tp_size),
        "{field} ({size}) must be divisible by tp_size ({tp_size}) for Qwen3 MoE tensor parallelism"
    );
    if let Some(group_size) = group_size {
        let local = size / tp_size;
        ensure!(
            group_size > 0 && local.is_multiple_of(group_size),
            "Qwen3 MoE tensor parallelism splits {field} ({size}) into {local} columns per rank at \
             tp_size {tp_size}, which is not a multiple of the quantization group_size \
             ({group_size}); the quantized down_proj scales and biases can only be split on whole \
             groups, so choose a tp_size for which {field} / tp_size is a multiple of {group_size}"
        );
    }
    Ok(())
}

fn local_qwen3_moe_args(
    args: &crate::models::qwen3_moe::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::qwen3_moe::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.num_key_value_heads >= plan.tp_size
            && args.num_key_value_heads.is_multiple_of(plan.tp_size),
        "num_key_value_heads ({}) must be divisible by tp_size ({}) for the current tensor-parallel runtime",
        args.num_key_value_heads,
        plan.tp_size
    );

    let group_size = qwen3_moe_quant_group_size(args);
    let has_moe_layers = (0..args.num_hidden_layers).any(|idx| args.is_moe_layer(idx));
    let has_dense_layers = (0..args.num_hidden_layers).any(|idx| !args.is_moe_layer(idx));
    if has_moe_layers {
        ensure_qwen3_moe_group_aligned(
            "moe_intermediate_size",
            args.moe_intermediate_size,
            plan.tp_size,
            group_size,
        )?;
    }
    // `intermediate_size` sizes only the dense MLP layers; a checkpoint with
    // none (every Qwen3 MoE release so far) never reads it.
    if has_dense_layers {
        ensure_qwen3_moe_group_aligned(
            "intermediate_size",
            args.intermediate_size,
            plan.tp_size,
            group_size,
        )?;
    }

    let mut local = args.clone();
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads /= plan.tp_size;
    if has_moe_layers {
        local.moe_intermediate_size /= plan.tp_size;
    }
    if has_dense_layers {
        local.intermediate_size /= plan.tp_size;
    }
    Ok(local)
}

fn local_qwen35_args(
    args: &crate::models::qwen3_5::Qwen35Config,
    plan: &ModelShardPlan,
) -> Result<crate::models::qwen3_5::Qwen35Config> {
    ensure!(
        args.num_experts == 0,
        "tensor-parallel runtime currently supports dense Qwen3.5 models only"
    );
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );
    ensure!(
        args.linear_num_value_heads.is_multiple_of(plan.tp_size),
        "linear_num_value_heads ({}) must be divisible by tp_size ({})",
        args.linear_num_value_heads,
        plan.tp_size
    );
    ensure!(
        args.linear_num_key_heads.is_multiple_of(plan.tp_size),
        "linear_num_key_heads ({}) must be divisible by tp_size ({})",
        args.linear_num_key_heads,
        plan.tp_size
    );
    ensure!(
        args.num_key_value_heads > 0,
        "num_key_value_heads must be greater than zero for Qwen3.5 tensor parallelism"
    );
    ensure!(
        if args.num_key_value_heads < plan.tp_size {
            plan.tp_size.is_multiple_of(args.num_key_value_heads)
        } else {
            args.num_key_value_heads.is_multiple_of(plan.tp_size)
        },
        "num_key_value_heads ({}) must divide tp_size ({}) or be divisible by it for Qwen3.5 tensor parallelism",
        args.num_key_value_heads,
        plan.tp_size
    );

    let mut local = args.clone();
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads = if args.num_key_value_heads < plan.tp_size {
        1
    } else {
        args.num_key_value_heads / plan.tp_size
    };
    local.linear_num_value_heads /= plan.tp_size;
    local.linear_num_key_heads /= plan.tp_size;
    local.intermediate_size /= plan.tp_size;
    local.tie_word_embeddings = false;
    Ok(local)
}

fn local_gemma3_args(
    args: &crate::models::gemma3::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::gemma3::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );
    ensure!(
        args.num_key_value_heads > 0,
        "num_key_value_heads must be greater than zero for Gemma3 tensor parallelism"
    );

    let mut local = args.clone();
    local.num_attention_heads /= plan.tp_size;
    if args.num_key_value_heads >= plan.tp_size
        && args.num_key_value_heads.is_multiple_of(plan.tp_size)
    {
        local.num_key_value_heads /= plan.tp_size;
    }
    local.intermediate_size /= plan.tp_size;
    Ok(local)
}

fn local_gemma4_args(
    args: &crate::models::gemma4::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::gemma4::ModelArgs> {
    let mut text_config = args.text_args();
    ensure!(
        text_config.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        text_config.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        text_config.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        text_config.intermediate_size,
        plan.tp_size
    );
    ensure!(
        text_config.num_key_value_heads > 0,
        "num_key_value_heads must be greater than zero for Gemma4 tensor parallelism"
    );
    ensure!(
        if text_config.num_key_value_heads < plan.tp_size {
            plan.tp_size.is_multiple_of(text_config.num_key_value_heads)
        } else {
            text_config.num_key_value_heads.is_multiple_of(plan.tp_size)
        },
        "num_key_value_heads ({}) must divide tp_size ({}) or be divisible by it for Gemma4 tensor parallelism",
        text_config.num_key_value_heads,
        plan.tp_size
    );

    // Full-attention layers take the global KV-head count under
    // `attention_k_eq_v` or a `per_layer_config` (`num_kv_heads_for_layer`).
    if text_config.attention_k_eq_v || text_config.per_layer_config.is_some() {
        let global_kv_heads = text_config
            .num_global_key_value_heads
            .unwrap_or(text_config.num_key_value_heads);
        ensure!(
            global_kv_heads > 0,
            "num_global_key_value_heads must be greater than zero for Gemma4 full-attention tensor parallelism"
        );
        ensure!(
            if global_kv_heads < plan.tp_size {
                plan.tp_size.is_multiple_of(global_kv_heads)
            } else {
                global_kv_heads.is_multiple_of(plan.tp_size)
            },
            "num_global_key_value_heads ({global_kv_heads}) must divide tp_size ({}) or be divisible by it for Gemma4 tensor parallelism",
            plan.tp_size
        );
        text_config.num_global_key_value_heads = Some(if global_kv_heads <= plan.tp_size {
            global_kv_heads
        } else {
            global_kv_heads / plan.tp_size
        });
    }

    text_config.num_attention_heads /= plan.tp_size;
    text_config.num_key_value_heads = if text_config.num_key_value_heads <= plan.tp_size {
        text_config.num_key_value_heads
    } else {
        text_config.num_key_value_heads / plan.tp_size
    };
    text_config.intermediate_size /= plan.tp_size;
    // The rank parses this config again, which re-applies `per_layer_config`;
    // restate it so that parse resolves to the per-rank shape set above.
    text_config.restate_per_layer_config();

    let mut local = args.clone();
    local.text_config =
        serde_json::to_value(text_config).context("failed to serialize Gemma4 text config")?;
    Ok(local)
}

fn local_ernie45_args(
    args: &crate::models::ernie4_5::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::ernie4_5::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );
    let num_kv_heads = args.num_kv_heads();
    ensure!(
        num_kv_heads > 0,
        "num_key_value_heads must be greater than zero for ERNIE 4.5 tensor parallelism"
    );
    ensure!(
        if num_kv_heads < plan.tp_size {
            plan.tp_size.is_multiple_of(num_kv_heads)
        } else {
            num_kv_heads.is_multiple_of(plan.tp_size)
        },
        "num_key_value_heads ({num_kv_heads}) must divide tp_size ({}) or be divisible by it for ERNIE 4.5 tensor parallelism",
        plan.tp_size
    );
    ensure!(
        !args.use_bias,
        "tensor-parallel runtime currently supports bias-free ERNIE 4.5 models only"
    );

    let mut local = args.clone();
    local.head_dim = Some(args.head_dim());
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads = Some(if num_kv_heads < plan.tp_size {
        1
    } else {
        num_kv_heads / plan.tp_size
    });
    local.intermediate_size /= plan.tp_size;
    Ok(local)
}

fn local_hunyuan_v1_dense_args(
    args: &crate::models::hunyuan_v1_dense::ModelArgs,
    plan: &ModelShardPlan,
) -> Result<crate::models::hunyuan_v1_dense::ModelArgs> {
    ensure!(
        args.num_attention_heads.is_multiple_of(plan.tp_size),
        "num_attention_heads ({}) must be divisible by tp_size ({})",
        args.num_attention_heads,
        plan.tp_size
    );
    ensure!(
        args.intermediate_size.is_multiple_of(plan.tp_size),
        "intermediate_size ({}) must be divisible by tp_size ({})",
        args.intermediate_size,
        plan.tp_size
    );
    ensure!(
        args.num_key_value_heads >= plan.tp_size
            && args.num_key_value_heads.is_multiple_of(plan.tp_size),
        "num_key_value_heads ({}) must be divisible by tp_size ({}) for the current tensor-parallel runtime",
        args.num_key_value_heads,
        plan.tp_size
    );
    ensure!(
        !args.attention_bias,
        "tensor-parallel runtime currently supports bias-free Hunyuan v1 dense models only"
    );

    let mut local = args.clone();
    local.head_dim = Some(args.head_dim());
    local.num_attention_heads /= plan.tp_size;
    local.num_key_value_heads /= plan.tp_size;
    local.intermediate_size /= plan.tp_size;
    Ok(local)
}

fn runtime_kind_for(summary: &TensorParallelPlanSummary) -> Option<TensorParallelRuntimeKind> {
    match summary.model_type {
        ModelType::Llama if is_llama_style_architecture(&summary.architecture) => {
            Some(TensorParallelRuntimeKind::LlamaStyle)
        }
        ModelType::Qwen2 if is_qwen2_architecture(&summary.architecture) => {
            Some(TensorParallelRuntimeKind::LlamaStyle)
        }
        ModelType::Qwen3 if is_qwen3_architecture(&summary.architecture) => {
            Some(TensorParallelRuntimeKind::Qwen3)
        }
        ModelType::Qwen3Moe if summary.architecture == "qwen3_moe" => {
            Some(TensorParallelRuntimeKind::Qwen3Moe)
        }
        ModelType::Qwen35 | ModelType::Qwen35VLM
            if is_qwen35_architecture(&summary.architecture) =>
        {
            Some(TensorParallelRuntimeKind::Qwen35)
        }
        ModelType::Gemma3 if is_gemma3_architecture(&summary.architecture) => {
            Some(TensorParallelRuntimeKind::Gemma3)
        }
        ModelType::Gemma4 | ModelType::Gemma4VLM
            if is_gemma4_architecture(&summary.architecture) =>
        {
            Some(TensorParallelRuntimeKind::Gemma4)
        }
        ModelType::Ernie45 if summary.architecture == "ernie4_5" => {
            Some(TensorParallelRuntimeKind::Ernie45)
        }
        ModelType::HunyuanV1Dense if summary.architecture == "hunyuan_v1_dense" => {
            Some(TensorParallelRuntimeKind::HunyuanV1Dense)
        }
        _ => None,
    }
}

fn is_llama_style_architecture(architecture: &str) -> bool {
    matches!(
        architecture,
        "llama" | "llama3" | "mistral" | "yi" | "tinyllama" | "vicuna"
    )
}

fn is_qwen2_architecture(architecture: &str) -> bool {
    matches!(architecture, "qwen2" | "qwen2.5")
}

fn is_qwen3_architecture(architecture: &str) -> bool {
    architecture == "qwen3"
}

fn is_qwen35_architecture(architecture: &str) -> bool {
    matches!(architecture, "qwen3_5" | "qwen3.5" | "qwen3_5_text")
}

fn is_gemma3_architecture(architecture: &str) -> bool {
    matches!(architecture, "gemma3" | "gemma3_text")
}

fn is_gemma4_architecture(architecture: &str) -> bool {
    matches!(architecture, "gemma4" | "gemma4_text")
}

fn gemma4_requires_loaded_model_fallback(
    config: &crate::models::gemma4::TextConfig,
    plan: &ModelShardPlan,
) -> bool {
    plan.tp_size > 1
        && config.num_key_value_heads == 1
        && config.hidden_size_per_layer_input > 0
        && config.num_kv_shared_layers > 0
}

fn split_batched_rank_caches<'a>(
    batch_caches: &'a mut [&mut [KVCache]],
    num_layers_per_rank: usize,
    num_ranks: usize,
    runtime: &str,
) -> Vec<Vec<&'a mut [KVCache]>> {
    batch_caches
        .iter_mut()
        .enumerate()
        .map(|(row_idx, caches)| {
            split_rank_caches(caches, num_layers_per_rank, num_ranks).unwrap_or_else(|error| {
                panic!("{runtime} batched cache mismatch at row {row_idx}: {error}")
            })
        })
        .collect()
}

fn concatenate_optional_cache_rows(
    rows: &[Option<&MlxArray>],
    state_name: &str,
) -> Option<UniquePtr<MlxArray>> {
    let template = rows.iter().find_map(|state| *state)?;
    let mut row_shape = mlxcel_core::array_shape(template);
    assert_eq!(
        row_shape[0], 1,
        "Qwen3.5 TP {state_name} cache rows must have batch dimension 1"
    );
    let dtype = mlxcel_core::array_dtype(template);
    row_shape[0] = 1;
    let materialized: Vec<UniquePtr<MlxArray>> = rows
        .iter()
        .map(|state| match state {
            Some(state) => {
                assert_eq!(
                    mlxcel_core::array_shape(state),
                    row_shape,
                    "Qwen3.5 TP {state_name} cache rows must have identical shapes"
                );
                mlxcel_core::copy(state)
            }
            None => mlxcel_core::zeros(&row_shape, dtype),
        })
        .collect();
    let refs: Vec<&MlxArray> = materialized.iter().map(|row| &**row).collect();
    Some(mlxcel_core::concatenate_many(&refs, 0))
}

fn qwen35_linear_forward_batched(
    attention: &crate::models::qwen3_5::Qwen35GatedDeltaNet,
    inputs: &MlxArray,
    mask: Option<&MlxArray>,
    caches: &mut [&mut crate::models::gated_delta::GatedDeltaCache],
) -> UniquePtr<MlxArray> {
    let conv_rows: Vec<Option<&MlxArray>> = caches
        .iter()
        .map(|cache| cache.conv_state.as_deref())
        .collect();
    let state_rows: Vec<Option<&MlxArray>> = caches
        .iter()
        .map(|cache| cache.state_cache.as_deref())
        .collect();
    let mut combined = crate::models::gated_delta::GatedDeltaCache::new();
    combined.conv_state = concatenate_optional_cache_rows(&conv_rows, "convolution");
    combined.state_cache = concatenate_optional_cache_rows(&state_rows, "recurrent");

    let output = attention.forward_hidden_tp(inputs, mask, Some(&mut combined));
    let seq_len = mlxcel_core::array_shape(inputs)[1];

    if let Some(conv_state) = combined.conv_state.take() {
        let shape = mlxcel_core::array_shape(&conv_state);
        for (row_idx, cache) in caches.iter_mut().enumerate() {
            // Per-row slice along axis 0, so it stays a slice plus `contiguous`
            // and is scheduled explicitly on a long prefill.
            let row = mlxcel_core::contiguous(
                &mlxcel_core::slice(
                    &conv_state,
                    &[row_idx as i32, 0, 0],
                    &[row_idx as i32 + 1, shape[1], shape[2]],
                ),
                false,
            );
            mlxcel_core::utils::schedule_prefill_state(&row, seq_len);
            cache.conv_state = Some(row);
        }
    }
    if let Some(state_cache) = combined.state_cache.take() {
        let shape = mlxcel_core::array_shape(&state_cache);
        for (row_idx, cache) in caches.iter_mut().enumerate() {
            cache.state_cache = Some(mlxcel_core::contiguous(
                &mlxcel_core::slice(
                    &state_cache,
                    &[row_idx as i32, 0, 0, 0],
                    &[row_idx as i32 + 1, shape[1], shape[2], shape[3]],
                ),
                false,
            ));
        }
    }
    for cache in caches.iter_mut() {
        cache.advance(seq_len);
    }
    output
}

fn split_rank_caches(
    caches: &mut [KVCache],
    num_layers_per_rank: usize,
    num_ranks: usize,
) -> Result<Vec<&mut [KVCache]>> {
    let expected = num_layers_per_rank * num_ranks;
    ensure!(
        caches.len() == expected,
        "tensor-parallel cache count mismatch: expected {expected}, got {}",
        caches.len()
    );

    let mut remaining = caches;
    let mut per_rank = Vec::with_capacity(num_ranks);
    for _ in 0..num_ranks {
        let (rank_caches, rest) = remaining.split_at_mut(num_layers_per_rank);
        per_rank.push(rank_caches);
        remaining = rest;
    }
    Ok(per_rank)
}

fn reduce_sum(parts: Vec<UniquePtr<MlxArray>>) -> UniquePtr<MlxArray> {
    let mut parts = parts.into_iter();
    let mut acc = parts.next().expect("reduce_sum requires at least one part");
    let dtype = mlxcel_core::array_dtype(&acc);
    if matches!(
        dtype,
        mlxcel_core::dtype::FLOAT16 | mlxcel_core::dtype::BFLOAT16
    ) {
        let mut acc_f32 = mlxcel_core::astype(&acc, mlxcel_core::dtype::FLOAT32);
        for part in parts {
            let part_f32 = mlxcel_core::astype(&part, mlxcel_core::dtype::FLOAT32);
            acc_f32 = mlxcel_core::add(&acc_f32, &part_f32);
        }
        acc = mlxcel_core::astype(&acc_f32, dtype);
    } else {
        for part in parts {
            acc = mlxcel_core::add(&acc, &part);
        }
    }
    acc
}

fn concat_last_dim(parts: Vec<UniquePtr<MlxArray>>) -> UniquePtr<MlxArray> {
    let mut parts = parts.into_iter();
    let mut acc = parts
        .next()
        .expect("concat_last_dim requires at least one part");
    for part in parts {
        acc = mlxcel_core::concatenate(&acc, &part, -1);
    }
    acc
}

fn reduce_sum_f32(parts: Vec<UniquePtr<MlxArray>>) -> UniquePtr<MlxArray> {
    let mut parts = parts.into_iter();
    let first = parts
        .next()
        .expect("reduce_sum_f32 requires at least one part");
    let mut acc = mlxcel_core::astype(&first, mlxcel_core::dtype::FLOAT32);
    for part in parts {
        let part_f32 = mlxcel_core::astype(&part, mlxcel_core::dtype::FLOAT32);
        acc = mlxcel_core::add(&acc, &part_f32);
    }
    acc
}

/// A 0-d tensor (the per-layer `k_scale`/`v_scale` scalars a ModelOpt NVFP4
/// checkpoint carries) has no axis to shard and every rank needs the same
/// value. The shard plan refuses an empty shape, so every shard function
/// copies such a tensor to each rank before consulting the plan.
fn replicated_scalar(tensor: &MlxArray, shape: &[usize]) -> Option<UniquePtr<MlxArray>> {
    shape.is_empty().then(|| mlxcel_core::copy(tensor))
}

fn shard_weight_map(weights: &WeightMap, plan: &ModelShardPlan, rank: usize) -> Result<WeightMap> {
    let mut sharded = HashMap::with_capacity(weights.len());
    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }
        let spec = compute_shard_spec(&logical_name, &shape, plan, rank)?;
        let sharded_tensor = shard_tensor(tensor, &spec)?;
        sharded.insert(name.clone(), sharded_tensor);
    }
    Ok(sharded)
}

fn shard_gemma3_weight_map(
    weights: &WeightMap,
    plan: &ModelShardPlan,
    rank: usize,
    args: &crate::models::gemma3::ModelArgs,
) -> Result<WeightMap> {
    let mut sharded = HashMap::with_capacity(weights.len());
    let replicate_kv = args.num_key_value_heads < plan.tp_size;

    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }

        let spec = if replicate_kv
            && (logical_name.ends_with(".self_attn.k_proj.weight")
                || logical_name.ends_with(".self_attn.v_proj.weight"))
        {
            ShardSpec {
                rank,
                tp_size: plan.tp_size,
                shard_axis: 0,
                start_index: 0,
                end_index: shape.first().copied().unwrap_or(0),
                padded: false,
                pad_count: 0,
                strategy: ShardStrategy::Replicated,
            }
        } else {
            compute_shard_spec(&logical_name, &shape, plan, rank)?
        };

        let sharded_tensor = shard_tensor(tensor, &spec)?;
        sharded.insert(name.clone(), sharded_tensor);
    }

    Ok(sharded)
}

fn gemma4_layer_index(name: &str) -> Option<usize> {
    let marker = ".layers.";
    let start = name.find(marker)? + marker.len();
    let rest = &name[start..];
    let end = rest.find('.')?;
    rest[..end].parse().ok()
}

fn gemma4_kv_shard_spec(
    logical_name: &str,
    shape: &[usize],
    plan: &ModelShardPlan,
    rank: usize,
    config: &crate::models::gemma4::TextConfig,
) -> Option<ShardSpec> {
    if !(logical_name.ends_with(".self_attn.k_proj.weight")
        || logical_name.ends_with(".self_attn.v_proj.weight"))
    {
        return None;
    }

    let layer_idx = gemma4_layer_index(logical_name)?;
    let is_full_attention = config.layer_types[layer_idx].as_str() == "full_attention";
    let total_kv_heads =
        if (config.attention_k_eq_v || config.per_layer_config.is_some()) && is_full_attention {
            config
                .num_global_key_value_heads
                .unwrap_or(config.num_key_value_heads)
        } else {
            config.num_key_value_heads
        };
    if total_kv_heads > plan.tp_size {
        return None;
    }
    Some(ShardSpec {
        rank,
        tp_size: plan.tp_size,
        shard_axis: 0,
        start_index: 0,
        end_index: shape.first().copied().unwrap_or(0),
        padded: false,
        pad_count: 0,
        strategy: ShardStrategy::Replicated,
    })
}

fn gemma4_quant_params(config: &crate::models::gemma4::TextConfig) -> (usize, usize) {
    config
        .quantization
        .as_ref()
        .map(|q| (q.group_size, q.bits))
        .unwrap_or((64, 4))
}

fn group_shard_range(total_groups: usize, tp_size: usize, rank: usize) -> (usize, usize) {
    let base = total_groups / tp_size;
    let remainder = total_groups % tp_size;
    let start = if rank < remainder {
        rank * (base + 1)
    } else {
        remainder * (base + 1) + (rank - remainder) * base
    };
    let size = if rank < remainder { base + 1 } else { base };
    (start, start + size)
}

fn gemma4_moe_intermediate_shard_spec(
    name: &str,
    logical_name: &str,
    shape: &[usize],
    plan: &ModelShardPlan,
    rank: usize,
    config: &crate::models::gemma4::TextConfig,
) -> Option<ShardSpec> {
    let is_gate_or_up = logical_name.ends_with(".experts.switch_glu.gate_proj.weight")
        || logical_name.ends_with(".experts.switch_glu.up_proj.weight");
    let is_down = logical_name.ends_with(".experts.switch_glu.down_proj.weight");
    if !is_gate_or_up && !is_down {
        return None;
    }

    let (group_size, bits) = gemma4_quant_params(config);
    let packed_per_u32 = 32 / bits;

    let total_groups = if is_gate_or_up {
        shape[1].div_ceil(group_size)
    } else if name.ends_with(".weight") {
        (shape[2] * packed_per_u32).div_ceil(group_size)
    } else {
        shape[2]
    };
    let (start_group, end_group) = group_shard_range(total_groups, plan.tp_size, rank);

    if is_gate_or_up {
        let start_index = start_group * group_size;
        let end_index = (end_group * group_size).min(shape[1]);
        return Some(ShardSpec {
            rank,
            tp_size: plan.tp_size,
            shard_axis: 1,
            start_index,
            end_index,
            padded: false,
            pad_count: 0,
            strategy: ShardStrategy::ColumnParallel,
        });
    }

    if name.ends_with(".weight") {
        let packed_per_group = group_size / packed_per_u32;
        let start_index = start_group * packed_per_group;
        let end_index = (end_group * packed_per_group).min(shape[2]);
        Some(ShardSpec {
            rank,
            tp_size: plan.tp_size,
            shard_axis: 2,
            start_index,
            end_index,
            padded: false,
            pad_count: 0,
            strategy: ShardStrategy::RowParallel,
        })
    } else {
        Some(ShardSpec {
            rank,
            tp_size: plan.tp_size,
            shard_axis: 2,
            start_index: start_group,
            end_index: end_group.min(shape[2]),
            padded: false,
            pad_count: 0,
            strategy: ShardStrategy::RowParallel,
        })
    }
}

fn shard_gemma4_weight_map(
    weights: &WeightMap,
    plan: &ModelShardPlan,
    rank: usize,
    args: &crate::models::gemma4::ModelArgs,
) -> Result<WeightMap> {
    let mut sharded = HashMap::with_capacity(weights.len());
    let text_config = args.text_args();

    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }

        let spec = if let Some(spec) =
            gemma4_kv_shard_spec(&logical_name, &shape, plan, rank, &text_config)
        {
            spec
        } else if let Some(spec) = gemma4_moe_intermediate_shard_spec(
            name,
            &logical_name,
            &shape,
            plan,
            rank,
            &text_config,
        ) {
            spec
        } else {
            compute_shard_spec(&logical_name, &shape, plan, rank)?
        };

        let sharded_tensor = shard_tensor(tensor, &spec)?;
        sharded.insert(name.clone(), sharded_tensor);
    }

    Ok(sharded)
}

/// The shard of one Qwen3 MoE MLP tensor, or `None` for a tensor that is not
/// an MLP projection (attention, norms, router, embeddings), which the shard
/// plan places.
///
/// Covers the stacked expert layout (`mlp.switch_mlp.{proj}`, `[experts, out,
/// in]`), the per-expert layout `SwitchGLU` stacks at load
/// (`mlp.experts.{e}.{proj}`, `[out, in]`) and the dense MLP of the
/// `mlp_only_layers` / `decoder_sparse_step` layers (`mlp.{proj}`). Experts
/// are split on `moe_intermediate_size`, dense layers on `intermediate_size`,
/// with the rank's range from [`super::compute_local_moe_shapes`] in
/// within-expert mode or [`super::compute_local_ffn_shapes`]. `gate_proj` and
/// `up_proj` are column-parallel on their output rows (axis `-2`, the same
/// rows for `.weight`, `.scales` and `.biases`); `down_proj` is row-parallel on
/// its last axis, whose length is the intermediate width scaled by the
/// packing (`.weight`) or by the group size (`.scales`/`.biases`), so the
/// range is scaled the same way and must land on whole elements.
fn qwen3_moe_mlp_shard_spec(
    logical_name: &str,
    shape: &[usize],
    rank: usize,
    tp_size: usize,
    expert_range: Option<&std::ops::Range<usize>>,
    dense_range: Option<&std::ops::Range<usize>>,
    args: &crate::models::qwen3_moe::ModelArgs,
) -> Result<Option<ShardSpec>> {
    let Some((module, proj)) = logical_name
        .strip_suffix(".weight")
        .and_then(|stem| stem.rsplit_once('.'))
    else {
        return Ok(None);
    };
    let is_column = matches!(proj, "gate_proj" | "up_proj");
    if !is_column && proj != "down_proj" {
        return Ok(None);
    }
    let is_expert = module.ends_with(".mlp.switch_mlp")
        || module
            .rsplit_once(".mlp.experts.")
            .is_some_and(|(_, idx)| idx.parse::<usize>().is_ok());
    let (range, intermediate) = if is_expert {
        (expert_range, args.moe_intermediate_size)
    } else if module.ends_with(".mlp") {
        (dense_range, args.intermediate_size)
    } else {
        return Ok(None);
    };
    // A tensor of a kind no layer of this config builds (an expert stack in a
    // config with no MoE layer, say) is never read by the rank model; leave
    // it to the plan, which replicates it, as the single-rank load ignores it.
    let Some(range) = range else {
        return Ok(None);
    };
    ensure!(
        shape.len() >= 2,
        "{logical_name}: expected a 2-D or 3-D MLP tensor, got shape {shape:?}"
    );

    let (shard_axis, start_index, end_index, strategy) = if is_column {
        let axis = shape.len() - 2;
        ensure!(
            shape[axis] == intermediate,
            "{logical_name}: expected {intermediate} output rows on axis {axis} to shard, got shape {shape:?}"
        );
        (axis, range.start, range.end, ShardStrategy::ColumnParallel)
    } else {
        let axis = shape.len() - 1;
        let len = shape[axis];
        ensure!(
            (range.start * len).is_multiple_of(intermediate)
                && (range.end * len).is_multiple_of(intermediate),
            "{logical_name}: the rank {rank} input range {range:?} of {intermediate} does not map to \
             whole elements of axis {axis} (length {len}) at tp_size {tp_size}"
        );
        (
            axis,
            range.start * len / intermediate,
            range.end * len / intermediate,
            ShardStrategy::RowParallel,
        )
    };
    Ok(Some(ShardSpec {
        rank,
        tp_size,
        shard_axis,
        start_index,
        end_index,
        padded: false,
        pad_count: 0,
        strategy,
    }))
}

fn shard_qwen3_moe_weight_map(
    weights: &WeightMap,
    plan: &ModelShardPlan,
    rank: usize,
    args: &crate::models::qwen3_moe::ModelArgs,
) -> Result<WeightMap> {
    let has_moe_layers = (0..args.num_hidden_layers).any(|idx| args.is_moe_layer(idx));
    let has_dense_layers = (0..args.num_hidden_layers).any(|idx| !args.is_moe_layer(idx));
    let expert_range = if has_moe_layers {
        let meta = super::compute_local_moe_shapes(&super::TPMoEConfig {
            tp_rank: rank,
            tp_size: plan.tp_size,
            num_experts: args.num_experts,
            experts_per_token: args.num_experts_per_tok,
            expert_intermediate_size: args.moe_intermediate_size,
            hidden_size: args.hidden_size,
            has_shared_expert: false,
            shared_expert_intermediate_size: None,
            mode: super::MoEParallelMode::WithinExpertSharding,
            activation: super::FFNActivationType::SiLU,
        })?;
        Some(meta.expert_ffn_meta.intermediate_range)
    } else {
        None
    };
    let dense_range = if has_dense_layers {
        let meta = super::compute_local_ffn_shapes(&super::TPFFNConfig {
            tp_rank: rank,
            tp_size: plan.tp_size,
            intermediate_size: args.intermediate_size,
            hidden_size: args.hidden_size,
            activation: super::FFNActivationType::SiLU,
        })?;
        Some(meta.intermediate_range)
    } else {
        None
    };

    let mut sharded = HashMap::with_capacity(weights.len());
    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }

        let sharded_tensor = match qwen3_moe_mlp_shard_spec(
            &logical_name,
            &shape,
            rank,
            plan.tp_size,
            expert_range.as_ref(),
            dense_range.as_ref(),
            args,
        )? {
            // An MLP shard is a strided view of the full tensor. The CUDA
            // `gather_qmm` kernels need the last two axes of the expert weight
            // and its scales row-contiguous and refuse the view, so each rank
            // gets its own contiguous copy (which also lets the full tensor
            // be released once every rank has materialized its slice).
            Some(spec) => mlxcel_core::contiguous(&*shard_tensor(tensor, &spec)?, false),
            None => shard_tensor(
                tensor,
                &compute_shard_spec(&logical_name, &shape, plan, rank)?,
            )?,
        };
        sharded.insert(name.clone(), sharded_tensor);
    }

    Ok(sharded)
}

fn shard_qwen35_weight_map(
    weights: &WeightMap,
    plan: &ModelShardPlan,
    rank: usize,
    args: &crate::models::qwen3_5::Qwen35Config,
) -> Result<WeightMap> {
    let mut sharded = HashMap::with_capacity(weights.len());
    let full_attn_replicate_kv = args.num_key_value_heads < plan.tp_size;
    let full_attn_head_dim = args
        .head_dim
        .unwrap_or(args.hidden_size / args.num_attention_heads);
    let ranks_per_kv = if full_attn_replicate_kv {
        plan.tp_size / args.num_key_value_heads
    } else {
        1
    };

    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }

        let sharded_tensor = if logical_name.ends_with(".linear_attn.in_proj_qkv.weight")
            || logical_name.ends_with(".linear_attn.conv1d.weight")
        {
            shard_qwen35_linear_qkv_tensor(
                tensor,
                rank,
                plan.tp_size,
                args.linear_num_key_heads,
                args.linear_key_head_dim,
                args.linear_num_value_heads,
                args.linear_value_head_dim,
            )?
        } else {
            let spec = if full_attn_replicate_kv
                && (logical_name.ends_with(".self_attn.k_proj.weight")
                    || logical_name.ends_with(".self_attn.v_proj.weight"))
            {
                let kv_index = rank / ranks_per_kv;
                let start_index = kv_index * full_attn_head_dim;
                let end_index = start_index + full_attn_head_dim;
                ShardSpec {
                    rank,
                    tp_size: plan.tp_size,
                    shard_axis: 0,
                    start_index,
                    end_index,
                    padded: false,
                    pad_count: 0,
                    strategy: ShardStrategy::ColumnParallel,
                }
            } else {
                compute_shard_spec(&logical_name, &shape, plan, rank)?
            };
            shard_tensor(tensor, &spec)?
        };

        sharded.insert(name.clone(), sharded_tensor);
    }

    Ok(sharded)
}

fn shard_ernie45_weight_map(
    weights: &WeightMap,
    plan: &ModelShardPlan,
    rank: usize,
    args: &crate::models::ernie4_5::ModelArgs,
) -> Result<WeightMap> {
    let mut sharded = HashMap::with_capacity(weights.len());
    let replicate_kv = args.num_kv_heads() < plan.tp_size;
    let head_dim = args.head_dim();
    let total_kv_heads = args.num_kv_heads();
    let ranks_per_kv = if replicate_kv {
        plan.tp_size / total_kv_heads
    } else {
        1
    };

    for (name, tensor) in weights {
        let logical_name = logical_weight_name(name);
        let shape = mlxcel_core::array_shape(tensor);
        let shape: Vec<usize> = shape
            .into_iter()
            .map(|dim| usize::try_from(dim).context("negative tensor dimension"))
            .collect::<Result<_>>()?;
        if let Some(scalar) = replicated_scalar(tensor, &shape) {
            sharded.insert(name.clone(), scalar);
            continue;
        }

        let spec = if replicate_kv
            && (logical_name.ends_with(".self_attn.k_proj.weight")
                || logical_name.ends_with(".self_attn.v_proj.weight"))
        {
            let kv_index = rank / ranks_per_kv;
            let start_index = kv_index * head_dim;
            let end_index = start_index + head_dim;
            ShardSpec {
                rank,
                tp_size: plan.tp_size,
                shard_axis: 0,
                start_index,
                end_index,
                padded: false,
                pad_count: 0,
                strategy: ShardStrategy::ColumnParallel,
            }
        } else {
            compute_shard_spec(&logical_name, &shape, plan, rank)?
        };

        let sharded_tensor = shard_tensor(tensor, &spec)?;
        sharded.insert(name.clone(), sharded_tensor);
    }

    Ok(sharded)
}

fn shard_qwen35_linear_qkv_tensor(
    tensor: &MlxArray,
    rank: usize,
    tp_size: usize,
    num_key_heads: usize,
    key_head_dim: usize,
    num_value_heads: usize,
    value_head_dim: usize,
) -> Result<UniquePtr<MlxArray>> {
    let total_k_dim = num_key_heads * key_head_dim;
    let total_v_dim = num_value_heads * value_head_dim;
    let local_k_dim = total_k_dim / tp_size;
    let local_v_dim = total_v_dim / tp_size;

    ensure!(
        total_k_dim.is_multiple_of(tp_size) && total_v_dim.is_multiple_of(tp_size),
        "Qwen3.5 linear attention dimensions must be divisible by tp_size"
    );

    let q = slice_axis0(tensor, rank * local_k_dim, rank * local_k_dim + local_k_dim)?;
    let k = slice_axis0(
        tensor,
        total_k_dim + rank * local_k_dim,
        total_k_dim + rank * local_k_dim + local_k_dim,
    )?;
    let v = slice_axis0(
        tensor,
        total_k_dim * 2 + rank * local_v_dim,
        total_k_dim * 2 + rank * local_v_dim + local_v_dim,
    )?;
    let qk = mlxcel_core::concatenate(&q, &k, 0);
    Ok(mlxcel_core::concatenate(&qk, &v, 0))
}

fn slice_axis0(
    tensor: &MlxArray,
    start_index: usize,
    end_index: usize,
) -> Result<UniquePtr<MlxArray>> {
    let shape = mlxcel_core::array_shape(tensor);
    ensure!(
        !shape.is_empty(),
        "cannot slice an empty-shaped tensor along axis 0"
    );
    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[0] = i32::try_from(start_index).context("slice start overflow")?;
    stops[0] = i32::try_from(end_index).context("slice end overflow")?;
    Ok(mlxcel_core::slice(tensor, &starts, &stops))
}

/// The prefill masks of a tensor-parallel Gemma 3 forward: the caller's
/// mask for every layer when there is one, else the single-process model's
/// own text prefill masks (`Gemma3Model::forward_with_caches_and_embeddings`),
/// so both run the same attention kernels (#3072, #2654). The global layers
/// take no mask: their prefill mask is plain bottom-right causal, which the
/// attention leaves to MLX's causal mode. The sliding mask is
/// [`crate::models::gemma3::text_prefill_sliding_mask`], `None` while the
/// keys fit the window or MLX's native window route is planned. Each rank's
/// attention has the same sharded geometry, so rank 0 plans for all.
fn gemma3_masks(
    mask: Option<&MlxArray>,
    seq_len: i32,
    h: &MlxArray,
    rank0_caches: &[crate::models::gemma3::Cache],
    rank0: &crate::models::Gemma3Model,
) -> (Option<UniquePtr<MlxArray>>, Option<UniquePtr<MlxArray>>) {
    if let Some(mask) = mask {
        return (Some(mlxcel_core::copy(mask)), Some(mlxcel_core::copy(mask)));
    }
    if seq_len == 1 {
        return (None, None);
    }

    let sliding_mask = if rank0.sliding_window_pattern > 1 {
        let sliding_live_len = gemma3_cache_live_len(&rank0_caches[0]);
        crate::models::gemma3::text_prefill_sliding_mask(
            &rank0.layers[0].self_attn,
            h,
            rank0_caches,
            seq_len,
            sliding_live_len,
            rank0.sliding_window,
        )
    } else {
        None
    };
    (None, sliding_mask)
}

fn gemma3_cache_live_len(cache: &crate::models::gemma3::Cache) -> i32 {
    match cache {
        crate::models::gemma3::Cache::Standard(cache) => {
            crate::models::gemma3::CacheInterface::live_len(cache)
        }
        crate::models::gemma3::Cache::Rotating(cache) => {
            crate::models::gemma3::CacheInterface::live_len(cache)
        }
    }
}

fn gemma3_layer_mask<'a>(
    layer_idx: usize,
    sliding_window_pattern: usize,
    global_mask: Option<&'a MlxArray>,
    sliding_mask: Option<&'a MlxArray>,
) -> Option<&'a MlxArray> {
    if sliding_window_pattern <= 1 {
        return global_mask;
    }
    let is_global = (layer_idx % sliding_window_pattern) == (sliding_window_pattern - 1);
    if is_global { global_mask } else { sliding_mask }
}

fn gemma3_cache_offset_ref(cache: &crate::models::gemma3::Cache) -> i32 {
    match cache {
        crate::models::gemma3::Cache::Standard(cache) => cache.offset,
        crate::models::gemma3::Cache::Rotating(cache) => cache.offset,
    }
}

fn gemma3_cache_interface(
    cache: &mut crate::models::gemma3::Cache,
) -> &mut dyn crate::models::gemma3::CacheInterface {
    match cache {
        crate::models::gemma3::Cache::Standard(cache) => cache,
        crate::models::gemma3::Cache::Rotating(cache) => cache,
    }
}

fn gemma4_masks(
    mask: Option<&MlxArray>,
    seq_len: i32,
    rank0_caches: &mut [crate::models::gemma4::Cache],
    config: &crate::models::gemma4::TextConfig,
) -> (Option<UniquePtr<MlxArray>>, Option<UniquePtr<MlxArray>>) {
    if let Some(mask) = mask {
        return (Some(mlxcel_core::copy(mask)), Some(mlxcel_core::copy(mask)));
    }
    if seq_len == 1 {
        return (None, None);
    }

    let global_offset = crate::models::gemma4::first_cache_offset(rank0_caches, "full_attention");
    let sliding_offset =
        crate::models::gemma4::first_cache_offset(rank0_caches, "sliding_attention");
    let sliding_effective_offset =
        sliding_offset.min((config.sliding_window as i32 - seq_len).max(0));

    (
        Some(mlxcel_core::utils::create_causal_mask(
            seq_len,
            global_offset,
        )),
        Some(mlxcel_core::utils::create_causal_mask_with_window(
            seq_len,
            sliding_effective_offset,
            Some(config.sliding_window as i32),
        )),
    )
}

fn gemma4_cache_offset_ref(cache: &crate::models::gemma4::Cache) -> i32 {
    match cache {
        crate::models::gemma4::Cache::Standard(cache) => cache.offset,
        crate::models::gemma4::Cache::Rotating(cache) => cache.offset,
    }
}

fn gemma4_cache_interface(
    cache: &mut crate::models::gemma4::Cache,
) -> &mut dyn crate::models::gemma4::CacheInterface {
    cache.as_interface()
}

fn qwen3_next_cache_offset_ref(cache: &crate::models::qwen3_next::Qwen3NextCache) -> i32 {
    match cache {
        crate::models::qwen3_next::Qwen3NextCache::Attention(cache) => cache.offset,
        crate::models::qwen3_next::Qwen3NextCache::Linear(cache) => cache.offset,
    }
}

fn load_qwen35_tp_text_weights(
    model_dir: &Path,
    full_config: &serde_json::Value,
    args: &crate::models::qwen3_5::Qwen35Config,
) -> Result<WeightMap> {
    if full_config.get("vision_config").is_none() {
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        return crate::models::qwen3_5::sanitize_moe_weights(weights, args)
            .map_err(anyhow::Error::msg);
    }

    let raw_weights =
        mlxcel_core::weights::load_weights_from_dir(model_dir).map_err(anyhow::Error::msg)?;
    let mut text_weights = WeightMap::new();

    for (key, value) in raw_weights {
        if key.starts_with("model.language_model.") || key.starts_with("language_model.model.") {
            let new_key = key
                .replace("model.language_model.", "model.")
                .replace("language_model.model.", "model.");
            text_weights.insert(new_key, value);
        } else if key.starts_with("language_model.lm_head.") {
            let new_key = key.replacen("language_model.", "", 1);
            text_weights.insert(new_key, value);
        } else if key.starts_with("lm_head.") || key.starts_with("model.") {
            text_weights.insert(key, value);
        }
    }

    let mut text_weights =
        crate::models::qwen3_5::sanitize_weights(text_weights, args).map_err(anyhow::Error::msg)?;
    crate::models::sanitize_tied_embeddings(&mut text_weights, full_config);
    Ok(text_weights)
}

fn qwen35_mrope_params(
    args: &crate::models::qwen3_5::Qwen35Config,
) -> Option<(Vec<i32>, f32, usize)> {
    let rope_parameters = args.rope_parameters.as_ref()?;
    let mrope_section = rope_parameters
        .get("mrope_section")
        .and_then(|value| value.as_array())
        .map(|values| {
            values
                .iter()
                .filter_map(|value| value.as_i64().map(|value| value as i32))
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![11, 11, 10]);
    let rope_theta = rope_parameters
        .get("rope_theta")
        .and_then(|value| value.as_f64())
        .map(|value| value as f32)
        .unwrap_or(10000000.0);
    Some((mrope_section, rope_theta, args.rope_dims() as usize))
}

fn logical_weight_name(name: &str) -> String {
    for suffix in [".scales", ".biases", ".bias"] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return format!("{prefix}.weight");
        }
    }
    name.to_string()
}

fn ensure_qwen35_lm_head_weights(weights: &mut WeightMap) {
    if weights.contains_key("lm_head.weight") {
        return;
    }
    if let Some(embed) = weights.get("model.embed_tokens.weight") {
        weights.insert("lm_head.weight".to_string(), mlxcel_core::copy(embed));
    }
    if let Some(scales) = weights.get("model.embed_tokens.scales") {
        weights.insert("lm_head.scales".to_string(), mlxcel_core::copy(scales));
    }
    if let Some(biases) = weights.get("model.embed_tokens.biases") {
        weights.insert("lm_head.biases".to_string(), mlxcel_core::copy(biases));
    }
}

fn shard_tensor(tensor: &MlxArray, spec: &ShardSpec) -> Result<UniquePtr<MlxArray>> {
    if spec.strategy == ShardStrategy::Replicated {
        return Ok(mlxcel_core::copy(tensor));
    }

    let shape = mlxcel_core::array_shape(tensor);
    ensure!(
        spec.shard_axis < shape.len(),
        "cannot shard tensor with shape {:?} on axis {}",
        shape,
        spec.shard_axis
    );

    let mut starts = vec![0; shape.len()];
    let mut stops = shape.clone();
    starts[spec.shard_axis] = i32::try_from(spec.start_index).context("shard start overflow")?;
    stops[spec.shard_axis] = i32::try_from(spec.end_index).context("shard stop overflow")?;
    Ok(mlxcel_core::slice(tensor, &starts, &stops))
}

#[cfg(test)]
#[path = "llama_runtime_tests.rs"]
mod tests;
