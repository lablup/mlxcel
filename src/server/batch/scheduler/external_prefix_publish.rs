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

//! Publication of full prompt chunks to the external prefix tier (issue
//! #3699, ADR 0011 "Read, write and reclaim": Publication).
//!
//! Runs at the donation of a finished sequence, a completed prompt boundary
//! at which the prompt's blocks are immutable. Only full chunks inside the
//! prompt are offered; the partial tail and the generated reply stay local.
//! For each chunk the store is not known to hold:
//!
//! 1. host staging is reserved, or the write is dropped (it is optional);
//! 2. the chunk's source blocks are pinned;
//! 3. the pending device writes are evaluated and the bytes copied to host;
//! 4. the pins are released, as soon as staging owns the bytes;
//! 5. the staged chunk is queued for the worker, which checksums, encodes
//!    and commits it without the scheduler.
//!
//! The reclaim loop is untouched: it releases a cold local entry at once,
//! and the copy made here keeps the prefix discoverable in the store.

use super::external_prefix::{ExternalPrefixRuntime, MAX_CHAIN_CHUNKS};
use super::*;
use crate::distributed::external_prefix::codec::ChunkSpec;
use crate::distributed::external_prefix::metrics::PublishDrop;
use crate::distributed::external_prefix::worker::PublishRequest;
use mlxcel_core::cache::PagedBlockId;

impl BatchScheduler {
    /// Offer the full prompt chunks of a finished pool-backed sequence to the
    /// external store. Never blocks on the store.
    ///
    /// Used by: `donate_finished_sequence_cache`, before the sequence is
    /// detached into the local prompt cache.
    pub(super) fn publish_external_prefix(
        &mut self,
        seq_id: SequenceId,
        ctx: &PromptCacheRequestContext,
        prompt_tokens: &[i32],
    ) {
        let Some(state) = self.external_prefix.as_ref() else {
            return;
        };
        let runtime = Arc::clone(&state.runtime);
        let chunk = runtime.chunk_tokens();
        let chunks = (prompt_tokens.len() / chunk).min(MAX_CHAIN_CHUNKS);
        if chunks == 0
            || ctx.lora_id.is_some()
            || ctx.mm_digest != crate::server::prompt_cache::MultimodalDigest::empty()
            || self.rope_regime_for(prompt_tokens.len()).is_some()
            || !self.sequence_is_pool_backed(seq_id)
        {
            return;
        }
        let Ok(chain) = runtime.chain(ctx, prompt_tokens, chunks) else {
            return;
        };
        let drop_with = |reason| runtime.metrics.record_publish_drop(reason);
        for (index, spec) in chain.into_iter().enumerate() {
            if runtime.worker.is_known(&spec.key()) {
                continue;
            }
            // A chunk is only reachable through its parents, so the first
            // one that cannot be written ends this boundary's publication.
            if runtime.worker.pending_writes() >= runtime.config.max_pending_writes {
                drop_with(PublishDrop::WriteBackpressure);
                break;
            }
            let bytes = spec.payload_bytes() * spec.shard_count();
            let Some(lease) = runtime.worker.staging().try_reserve(bytes) else {
                drop_with(PublishDrop::StagingFull);
                break;
            };
            match self.stage_external_chunk(&runtime, seq_id, index, &spec) {
                Ok(shards) => {
                    if !runtime.worker.submit_publish(PublishRequest {
                        spec,
                        shards,
                        lease,
                    }) {
                        break;
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        seq_id = %seq_id,
                        chunk = index,
                        "external prefix publication skipped: {err}"
                    );
                    drop_with(PublishDrop::SourceUnavailable);
                    break;
                }
            }
        }
    }

    /// Copy chunk `index` of `seq_id` into host memory, one dense
    /// `[K/V, token, head, head_dim]` payload per layer. The source blocks
    /// are pinned only for the duration of this call.
    fn stage_external_chunk(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        seq_id: SequenceId,
        index: usize,
        spec: &ChunkSpec,
    ) -> Result<Vec<Box<[u8]>>, String> {
        let chunk = runtime.chunk_tokens();
        let (start, end) = (index * chunk, (index + 1) * chunk);
        // Resolve the immutable full blocks of this chunk, layer by layer.
        let blocks: Vec<Vec<PagedBlockId>> = {
            let state = self
                .engine
                .pool()
                .get_paged_state(seq_id)
                .ok_or("the sequence has no paged state")?;
            let block = state.block_size.max(1);
            if block != runtime.block_tokens() || state.layers.len() != spec.shard_count() {
                return Err("the pool layout changed".to_string());
            }
            state
                .layers
                .iter()
                .map(|layer| {
                    // A trimmed or windowed layer no longer holds the prompt
                    // from token zero.
                    if layer.len < end
                        || layer.logical_start != 0
                        || layer.block_base != 0
                        || layer.window.is_some()
                    {
                        return Err("the prompt prefix is no longer whole".to_string());
                    }
                    (start / block..end / block)
                        .map(|abs| layer.block_at(abs).ok_or("missing block".to_string()))
                        .collect()
                })
                .collect::<Result<_, String>>()?
        };
        let pinned = self.pin_external_source(runtime, &blocks)?;
        let staged = self.copy_external_source(runtime, &blocks, spec.payload_bytes());
        self.unpin_external_source(runtime, &pinned);
        staged
    }

    /// Pin every source block; on failure release what was pinned.
    fn pin_external_source(
        &mut self,
        runtime: &ExternalPrefixRuntime,
        blocks: &[Vec<PagedBlockId>],
    ) -> Result<Vec<PagedBlockId>, String> {
        let mut pinned = Vec::new();
        let result = {
            let mut pool = self
                .engine
                .pool_mut()
                .paged_pool_mut()
                .ok_or("no paged pool")?;
            blocks.iter().flatten().try_for_each(|id| {
                pool.retain_block(*id)?;
                pinned.push(*id);
                Ok::<_, String>(())
            })
        };
        runtime
            .metrics
            .source_pins
            .fetch_add(pinned.len() as u64, Ordering::Relaxed);
        if let Err(err) = result {
            self.unpin_external_source(runtime, &pinned);
            return Err(err);
        }
        Ok(pinned)
    }

    fn unpin_external_source(&mut self, runtime: &ExternalPrefixRuntime, pinned: &[PagedBlockId]) {
        if let Some(mut pool) = self.engine.pool_mut().paged_pool_mut() {
            for id in pinned {
                if let Err(err) = pool.release_block(*id) {
                    tracing::error!("external prefix: releasing a source pin failed: {err}");
                }
            }
        }
        runtime
            .metrics
            .source_pins
            .fetch_sub(pinned.len() as u64, Ordering::Relaxed);
    }

    /// Evaluate and copy the pinned blocks to host memory.
    fn copy_external_source(
        &self,
        runtime: &ExternalPrefixRuntime,
        blocks: &[Vec<PagedBlockId>],
        payload_bytes: usize,
    ) -> Result<Vec<Box<[u8]>>, String> {
        let pool = self
            .engine
            .pool()
            .paged_pool_ref()
            .ok_or("no paged pool")?;
        let mut shards = Vec::with_capacity(blocks.len());
        for (layer_idx, ids) in blocks.iter().enumerate() {
            let mut keys = Vec::with_capacity(ids.len());
            let mut values = Vec::with_capacity(ids.len());
            for id in ids {
                let (k, v) = pool.read_block_contents(*id, layer_idx)?;
                keys.push(k);
                values.push(v);
            }
            let mut payload = Vec::with_capacity(payload_bytes);
            for side in [&keys, &values] {
                // Block slabs are [block, head, head_dim]; stacking them along
                // axis 0 is the codec's [token, head, head_dim] order.
                let refs: Vec<&mlxcel_core::MlxArray> = side.iter().map(|a| &**a).collect();
                let dense = mlxcel_core::concatenate_many(&refs, 0);
                if mlxcel_core::array_dtype(&dense) != runtime.dtype {
                    return Err("the pool element type changed".to_string());
                }
                mlxcel_core::try_eval(&dense).map_err(|err| err.to_string())?;
                payload.extend_from_slice(&mlxcel_core::array_to_raw_bytes(&dense));
            }
            if payload.len() != payload_bytes {
                return Err(format!(
                    "layer {layer_idx} staged {} bytes, the layout expects {payload_bytes}",
                    payload.len()
                ));
            }
            shards.push(payload.into_boxed_slice());
        }
        Ok(shards)
    }
}
