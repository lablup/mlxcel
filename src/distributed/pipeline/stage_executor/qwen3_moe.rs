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

//! Qwen3 MoE stage-local executor for pipeline-parallel inference (#2404).
//!
//! The decoder layer is the one `src/models/qwen3_moe.rs` builds: Qwen3's
//! q/k-normed attention with a routed `SwitchGLU` MLP, or a dense MLP on the
//! layers `decoder_sparse_step` / `mlp_only_layers` exclude. The MoE/dense
//! choice is made by the absolute layer index, so a stage that starts in the
//! middle of the stack builds the same block the single-process model does.
//!
//! The single-process loader has no whole-map sanitizer: per-expert tensors
//! (`mlp.experts.{e}.{proj}`) are stacked into the `switch_mlp` planes by the
//! shared `SwitchGLU` loader, which reads only that layer's own keys. Trimming
//! the map to the stage range first therefore keeps every expert of every
//! layer the stage owns, for both the per-expert and the pre-stacked layout.
//!
//! Stage boundaries are safe at any layer index in `0..num_hidden_layers`:
//! the layers share nothing beyond their own KV cache.

use std::path::Path;

use anyhow::{Result, anyhow, ensure};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, copy};

use crate::distributed::pipeline::partial_loading::filter_weight_map;
use crate::models;
use crate::models::sanitize_config_json;

use super::common::{TransformerStageLayer, TransformerStageModel};
use super::{FamilyStageExecutor, LayerFilter, StageExecutionInput, StageExecutionOutput};

pub struct Qwen3MoeStageExecutor {
    model: TransformerStageModel<Qwen3MoeStageLayer>,
}

impl Qwen3MoeStageExecutor {
    pub fn load(model_dir: &Path, filter: &LayerFilter, stage_index: usize) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|err| anyhow!("failed to read {}: {}", config_path.display(), err))?;
        let config_str = sanitize_config_json(&config_str);
        let mut args: models::qwen3_moe::ModelArgs = serde_json::from_str(&config_str)
            .map_err(|err| anyhow!("failed to parse {}: {}", config_path.display(), err))?;
        args.set_checkpoint_label(model_dir);

        ensure!(
            filter.layer_range.end <= args.num_hidden_layers,
            "stage {} layer range {}..{} exceeds Qwen3 MoE transformer depth {}",
            stage_index,
            filter.layer_range.start,
            filter.layer_range.end,
            args.num_hidden_layers
        );

        let mut weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        let mut effective_filter = filter.clone();
        if args.tie_word_embeddings && filter.has_lm_head {
            effective_filter.has_embedding = true;
        }
        filter_weight_map(&mut weights, &effective_filter);

        let group_size = args.group_size();
        let bits = args.bits();

        let embed_tokens = if filter.has_embedding {
            Some(
                UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", group_size, bits)
                    .map_err(anyhow::Error::msg)?,
            )
        } else {
            None
        };

        // One RoPE table for the stage, duplicated into each layer, as the
        // single-process `Qwen3MoeModel::from_weights` does.
        let rope = args.rope_scaling_kind();
        let mut layers = Vec::with_capacity(filter.num_layers());
        for layer_idx in filter.layer_range.clone() {
            let layer = models::qwen3_moe::DecoderLayer::from_weights_with_rope(
                &weights, &args, layer_idx, &rope,
            )
            .map_err(anyhow::Error::msg)?;
            layers.push(Qwen3MoeStageLayer(layer));
        }

        let (norm, lm_head) = if filter.has_lm_head {
            let norm_weight = get_weight_copy(&weights, "model.norm.weight")?;
            let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);
            let lm_head = if args.tie_word_embeddings {
                UnifiedLinear::from_weights(&weights, "model.embed_tokens", group_size, bits)
                    .map_err(anyhow::Error::msg)?
            } else {
                UnifiedLinear::from_weights(&weights, "lm_head", group_size, bits)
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

impl FamilyStageExecutor for Qwen3MoeStageExecutor {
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

struct Qwen3MoeStageLayer(models::qwen3_moe::DecoderLayer);

impl TransformerStageLayer for Qwen3MoeStageLayer {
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
