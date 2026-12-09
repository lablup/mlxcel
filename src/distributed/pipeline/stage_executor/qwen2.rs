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

//! Qwen2 / Qwen2.5 stage-local executor for pipeline-parallel inference
//! (#2404).
//!
//! `src/models/qwen2.rs` is the Llama 3 decoder under another name: the same
//! `ModelArgs` and `TransformerBlock`, with the q/k/v bias picked up from the
//! checkpoint by the fused QKV loader and no q/k norm. The stage is therefore
//! built by the Llama stage loader, which also handles tied embeddings (the
//! last stage loads `model.embed_tokens` for its LM head when
//! `tie_word_embeddings` is set, as most small Qwen2.5 checkpoints do).
//!
//! The family keeps its own [`super::StageFamily::Qwen2`] handshake name, so
//! a cluster advertises Qwen2 support explicitly rather than through the
//! Llama entry. LoRA composition is not opened for it here: the registry
//! refuses an adapter for this family through `ensure_no_adapter`.

use std::path::Path;

use anyhow::Result;
use mlxcel_core::MlxArray;
use mlxcel_core::layers::KVCache;

use super::llama::LlamaStageExecutor;
use super::{FamilyStageExecutor, LayerFilter, StageExecutionInput, StageExecutionOutput};

pub struct Qwen2StageExecutor {
    inner: LlamaStageExecutor,
}

impl Qwen2StageExecutor {
    pub fn load(model_dir: &Path, filter: &LayerFilter, stage_index: usize) -> Result<Self> {
        Ok(Self {
            inner: LlamaStageExecutor::load(model_dir, filter, stage_index, None)?,
        })
    }
}

impl FamilyStageExecutor for Qwen2StageExecutor {
    fn make_caches(&self) -> Vec<KVCache> {
        self.inner.make_caches()
    }

    fn execute(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> Result<StageExecutionOutput> {
        self.inner.execute(input, caches, mask)
    }

    fn execute_last_row(
        &self,
        input: StageExecutionInput<'_>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: Option<usize>,
    ) -> Result<StageExecutionOutput> {
        self.inner.execute_last_row(input, caches, mask, last_pos)
    }
}
