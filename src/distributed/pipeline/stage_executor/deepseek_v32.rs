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

//! DeepSeek-V3.2 stage-local executor for pipeline-parallel inference
//! (#2404).
//!
//! DeepSeek-V3.2 is DeepSeek V3 (MLA, grouped-routing MoE after
//! `first_k_dense_replace` dense layers, an MTP trailer at index
//! `num_hidden_layers`) plus the DSA lightning indexer in every attention
//! layer. Three properties decide how a stage is built:
//!
//! - **Whole-map sanitation first.** `sanitize_weights_with_args` drops the
//!   MTP trailer, splits `kv_b_proj` into `embed_q` / `unembed_out` and stacks
//!   the routed experts. It runs on the full weight map before
//!   `filter_weight_map` trims it to the stage, as the DeepSeek V3 executor
//!   does, so no stage is left with undecomposed or unstacked keys.
//! - **The indexer state lives in the layer's own cache.** The indexer keys
//!   are stored on that layer's `KVCache`, so the state of every layer stays
//!   on the stage that owns the layer and nothing extra crosses a stage
//!   boundary; the boundary activation is the plain `hidden_size` residual.
//! - **Any boundary in `0..num_hidden_layers` is valid**, including one
//!   between two indexer layers, and the partitioner sees exactly
//!   `num_hidden_layers` blocks because the MTP trailer is stripped.
//!
//! The stage model itself is the one GLM-MoE-DSA already runs on
//! ([`DeepSeekV32StageModel`]); this executor feeds it a native
//! DeepSeek-V3.2 config instead of a converted GLM one.

use std::path::Path;

use anyhow::{Result, anyhow, ensure};
use mlxcel_core::MlxArray;
use mlxcel_core::layers::KVCache;

use crate::distributed::pipeline::partial_loading::filter_weight_map;
use crate::models::deepseek_v32::{DeepSeekV32StageModel, ModelArgs};
use crate::models::{self, DeepSeekV32Model};

use super::{FamilyStageExecutor, LayerFilter, StageExecutionInput, StageExecutionOutput};

pub struct DeepSeekV32StageExecutor {
    model: DeepSeekV32StageModel,
}

impl DeepSeekV32StageExecutor {
    pub fn load(model_dir: &Path, filter: &LayerFilter, stage_index: usize) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|err| anyhow!("failed to read {}: {}", config_path.display(), err))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|err| anyhow!("failed to parse {}: {}", config_path.display(), err))?;

        ensure!(
            filter.layer_range.end <= args.num_hidden_layers,
            "stage {} layer range {}..{} exceeds DeepSeek-V3.2 transformer depth {}",
            stage_index,
            filter.layer_range.start,
            filter.layer_range.end,
            args.num_hidden_layers
        );

        // Full-model sanitation (MTP trailer strip, kv_b_proj split, expert
        // stacking) before the stage trim; see the module docs.
        let weights = models::load_text_weights(model_dir, None).map_err(anyhow::Error::msg)?;
        let mut weights = DeepSeekV32Model::sanitize_weights_with_args(weights, &args)
            .map_err(anyhow::Error::msg)?;

        let mut effective_filter = filter.clone();
        if args.tie_word_embeddings && filter.has_lm_head {
            effective_filter.has_embedding = true;
        }
        filter_weight_map(&mut weights, &effective_filter);

        Ok(Self {
            model: DeepSeekV32StageModel::from_filtered_weights(
                &weights,
                &args,
                filter,
                stage_index,
            )
            .map_err(anyhow::Error::msg)?,
        })
    }
}

impl FamilyStageExecutor for DeepSeekV32StageExecutor {
    fn make_caches(&self) -> Vec<KVCache> {
        self.model.make_caches()
    }

    fn execute(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> Result<StageExecutionOutput> {
        self.execute_last_row(input, caches, mask, None)
    }

    /// The final stage slices the hidden state at `last_pos` before the final
    /// norm and LM head, so the head runs on one row (#3081). A non-final
    /// stage ignores `last_pos`. The DSA layers build their own causal (and,
    /// past `index_topk`, sparse) mask, as in the single-process forward.
    fn execute_last_row(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput> {
        match input {
            StageExecutionInput::TokenIds(input_ids) => self
                .model
                .execute_from_token_ids(input_ids, caches, last_pos)
                .map_err(anyhow::Error::msg),
            StageExecutionInput::HiddenStates(hidden_states) => self
                .model
                .execute_from_hidden_states(mlxcel_core::copy(hidden_states), caches, last_pos)
                .map_err(anyhow::Error::msg),
        }
    }
}
