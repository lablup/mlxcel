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

use std::path::Path;

use anyhow::{Result, anyhow, ensure};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, copy};

use crate::models;
use crate::models::sanitize_config_json;

use super::common::{TransformerStageLayer, TransformerStageModel};
use super::{FamilyStageExecutor, LayerFilter, StageExecutionInput, StageExecutionOutput};
use crate::distributed::pipeline::partial_loading::filter_weight_map;

pub struct LlamaStageExecutor {
    model: TransformerStageModel<LlamaStageLayer>,
}

impl LlamaStageExecutor {
    pub fn load(
        model_dir: &Path,
        filter: &LayerFilter,
        stage_index: usize,
        adapter_path: Option<&Path>,
    ) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|err| anyhow!("failed to read {}: {}", config_path.display(), err))?;
        let config_str = sanitize_config_json(&config_str);
        let mut args: models::llama3::ModelArgs = serde_json::from_str(&config_str)
            .map_err(|err| anyhow!("failed to parse {}: {}", config_path.display(), err))?;
        args.set_checkpoint_label(model_dir);

        // The tied-head verdict is taken from the checkpoint before any weight
        // is read: `load_text_weights` below synthesizes `lm_head.weight` on a
        // tied checkpoint, so validating against its map would accept an
        // output-head pair the single-process loaders refuse, and this stage
        // then builds its output projection from `model.embed_tokens` and
        // never reads the fused copy (#1577). A `model.embed_tokens` pair on a
        // checkpoint whose config ties the head is accepted (#2421): the
        // shared fusion folds it into the matrix this stage's embedding and
        // head both read, which is what the single-process paths apply. On a
        // checkpoint tied only by a missing `lm_head.weight` the head below is
        // built from the copy `load_text_weights` made before fusion, so the
        // verdict still refuses that pair (#2332).
        if let Some(path) = adapter_path {
            crate::lora::reject_tied_output_head_adapter(model_dir, path)?;
        }

        let mut weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        let mut effective_filter = filter.clone();
        if args.tie_word_embeddings && filter.has_lm_head {
            effective_filter.has_embedding = true;
        }

        // Compose LoRA adapter deltas into the base weights (stage-local).
        // This must run BEFORE filter_weight_map so that the adapter can
        // address the same base keys the filter will later trim. The
        // adapter loader itself only pulls in tensors whose layer index
        // falls inside this stage's range, avoiding wasteful reads of
        // adapter tensors owned by other stages.
        if let Some(path) = adapter_path {
            // Zero applied pairs is a valid outcome here and must never be
            // gated on, unlike the whole-model path: an adapter may target a
            // subset of the model's layers, so a stage that owns none of them
            // legitimately applies nothing. The count is logged with the stage
            // index because the loader's own log line cannot name the stage.
            let fused =
                crate::lora::apply_stage_lora_adapter(&mut weights, path, &effective_filter)?;
            tracing::debug!(
                "stage {stage_index} applied {fused} LoRA pair(s) from {}",
                path.display()
            );
        }

        filter_weight_map(&mut weights, &effective_filter);

        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens = if filter.has_embedding {
            Some(
                UnifiedEmbedding::from_weights_with_shape(
                    &weights,
                    "model.embed_tokens",
                    group_size,
                    bits,
                    args.vocab_size,
                    args.hidden_size,
                )
                .map_err(anyhow::Error::msg)?,
            )
        } else {
            None
        };

        // Resolved once for the whole stage: `from_weights` would rebuild the
        // `rope_scaling` table (a `powf` loop plus a blocking MLX eval) for
        // every layer this stage owns.
        let rope = args.rope_scaling_kind();
        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            let layer = models::llama3::TransformerBlock::from_weights_with_rope(
                &weights, &args, layer_idx, &rope,
            )
            .map_err(anyhow::Error::msg)?;
            layers.push(LlamaStageLayer(layer));
        }

        let (norm, lm_head) = if filter.has_lm_head {
            let norm_weight = get_weight_copy(&weights, "model.norm.weight")?;
            let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);
            let lm_head = if args.tie_word_embeddings {
                UnifiedLinear::from_weights_with_input_width(
                    &weights,
                    "model.embed_tokens",
                    group_size,
                    bits,
                    args.hidden_size,
                )
                .map_err(anyhow::Error::msg)?
            } else {
                UnifiedLinear::from_weights_with_input_width(
                    &weights,
                    "lm_head",
                    group_size,
                    bits,
                    args.hidden_size,
                )
                .map_err(anyhow::Error::msg)?
            };
            (Some(norm), Some(lm_head))
        } else {
            (None, None)
        };

        ensure!(
            !layers.is_empty(),
            "stage {} did not load any layers from range {}..{}",
            stage_index,
            filter.layer_range.start,
            filter.layer_range.end
        );

        Ok(Self {
            model: TransformerStageModel::new(filter.clone(), embed_tokens, layers, norm, lm_head)?,
        })
    }
}

impl FamilyStageExecutor for LlamaStageExecutor {
    fn make_caches(&self) -> Vec<KVCache> {
        self.model.make_caches()
    }

    fn execute(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> Result<StageExecutionOutput> {
        self.model.execute(input, caches, mask)
    }

    fn execute_last_row(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput> {
        self.model.execute_last_row(input, caches, mask, last_pos)
    }
}

struct LlamaStageLayer(models::llama3::TransformerBlock);

impl TransformerStageLayer for LlamaStageLayer {
    fn forward(
        &self,
        hidden: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.0.forward(hidden, cache, mask)
    }
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>> {
    weights
        .get(name)
        .map(|weight| copy(weight))
        .ok_or_else(|| anyhow!("weight not found: {}", name))
}

#[cfg(test)]
#[path = "llama_adapter_tests.rs"]
mod adapter_tests;
