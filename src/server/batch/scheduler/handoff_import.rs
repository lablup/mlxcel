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

//! Importing a handed-off sequence in bounded steps (#4353).
//!
//! [`ParsedHandoff::parse`] checks the payload and needs no MLX state, so the
//! decode role runs it off its loop. [`BatchScheduler::begin_handoff_import`]
//! then allocates the sequence, each [`BatchScheduler::step_handoff_import`]
//! writes and evaluates some of its blocks, and
//! [`BatchScheduler::finish_handoff_import`] puts it into the batch. Until then
//! the caller owns the import, and ends it with
//! [`BatchScheduler::abort_handoff_import`].

use std::collections::HashMap;

use bytes::Bytes;

use super::block_reclaim::PagedBlockReclaimer;
use super::*;
use crate::distributed::disaggregated::handoff_impl::{HandoffShape, allocate_handoff_sequence};
use crate::distributed::kv_cache_serde::{
    CacheIngestLimits, CacheMetadata, RawTensorData, deserialize, reconstruct_stacked_mlx_array,
    validate_paged_payload, validate_raw_tensor,
};
use crate::server::batch::generation_bounds::GenerationBounds;
use mlxcel_core::cache::{PagedBlockNeed, PagedRestore, PagedSequenceState};
use mlxcel_core::sampling_row_step::AcceptedFeedback;

/// KV bytes one step writes and evaluates. The step holds the active streams,
/// for about as long as the arrival of one payload part does. Tests write one
/// block per step, since the KV of their models is tiny, unless they set
/// [`TEST_STEP_BYTES`].
#[cfg(not(test))]
const STEP_BYTES: usize = 32 << 20;

fn step_bytes() -> usize {
    #[cfg(test)]
    return TEST_STEP_BYTES.get();
    #[cfg(not(test))]
    STEP_BYTES
}

const LOST_BLOCKS: &str = "an active request needed the KV blocks of the handoff";

#[cfg(test)]
thread_local! {
    /// Runs before each step of an import on this thread.
    pub(crate) static BEFORE_STEP: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
    /// Calls of [`BatchScheduler::submit_gpu_work`] that submitted something.
    pub(crate) static GPU_SUBMISSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEST_STEP_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    /// The failure of the work that the next step finds submitted.
    static SUBMITTED_WORK_FAILURE: std::cell::Cell<Option<String>> =
        const { std::cell::Cell::new(None) };
}

/// A handoff payload that passed every check. Its tensors are views of the
/// payload.
pub(crate) struct ParsedHandoff {
    table: PagedSequenceState,
    /// The keys and values of each block, by its id on the prefill node.
    blocks: HashMap<u64, (RawTensorData, RawTensorData)>,
    metadata: CacheMetadata,
    prompt_tokens: Vec<i32>,
    generated_tokens: Vec<i32>,
    ticketed: bool,
}

impl ParsedHandoff {
    /// Parse `payload` and check all of it against what this node's model takes.
    ///
    /// A ticketed transfer names its prompt length in `prompt`. Its KV must
    /// cover exactly that prompt, and it carries only the token already emitted
    /// by prefill.
    pub(crate) fn parse(
        payload: &Bytes,
        shape: &HandoffShape,
        prompt: Option<u32>,
    ) -> anyhow::Result<Self> {
        let limits = CacheIngestLimits::default();
        let state = deserialize::decode_cache_frame(payload, &limits, prompt.is_some())?;
        anyhow::ensure!(
            prompt.is_none_or(|n| n != 0
                && state.token_history.len() == n as usize
                && state.generated_tokens.len() == 1),
            "ticket does not match the prefill boundary"
        );
        // Out-of-range ids would index past the embedding and the logits.
        anyhow::ensure!(
            state
                .token_history
                .iter()
                .chain(&state.generated_tokens)
                .all(|id| (0..shape.vocab).contains(id)),
            "the handoff carries a token id outside the vocabulary"
        );
        validate_paged_payload(&state, &limits, Some(&shape.geometry))?;
        let table = state
            .paged_state
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the handoff carries no paged KV"))?
            .to_runtime()?;
        let mut metadata = state.metadata;
        if prompt.is_some() {
            let prompt = state.token_history.len();
            let blocks = prompt.div_ceil(shape.geometry.block_size);
            for (layer, kept) in table.layers.iter().zip(shape.kept_layers.iter()) {
                let (len, blocks) = if *kept { (prompt, blocks) } else { (0, 0) };
                anyhow::ensure!(
                    layer.len == len && layer.logical_start == 0 && layer.block_ids.len() == blocks,
                    "the KV of the handoff does not cover the prompt"
                );
            }
            // What a finished prefill records.
            metadata.prompt_len = prompt;
            metadata.current_offset = i32::try_from(prompt)?.saturating_add(1);
        }
        let blocks = state
            .paged_blocks
            .into_iter()
            .map(|block| {
                validate_raw_tensor(&block.keys)?;
                validate_raw_tensor(&block.values)?;
                Ok((block.block_id, (block.keys, block.values)))
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            table,
            blocks,
            metadata,
            prompt_tokens: state.token_history,
            generated_tokens: state.generated_tokens,
            ticketed: prompt.is_some(),
        })
    }
}

/// What the decode node's request layer knows about a handed-off request.
pub(crate) struct HandoffRequest {
    pub max_tokens: usize,
    pub sampling: mlxcel_core::generate::SamplingConfig,
    pub reasoning_budget: i32,
    pub thinking_enter_block_on_start: bool,
    pub response_tx: mpsc::Sender<GenerateEvent>,
    /// The sampler state after the prefill node's token, from a ticketed
    /// transfer.
    pub feedback: Option<AcceptedFeedback>,
}

/// A sequence whose KV is being written. It owns all its blocks from the start,
/// and is not in the batch.
#[must_use = "finish or abort the import, or its blocks leak"]
pub(crate) struct HandoffImport {
    seq: Box<SequenceInfo>,
    restore: PagedRestore,
    blocks: HashMap<u64, (RawTensorData, RawTensorData)>,
    metadata: CacheMetadata,
}

impl BatchScheduler {
    /// Allocate the sequence of `parsed` with all its blocks. It has no KV yet.
    ///
    /// The budget must have room for these blocks and for the next token of
    /// every row. Cached prefixes make way for that, active rows do not.
    pub(crate) fn begin_handoff_import(
        &mut self,
        parsed: ParsedHandoff,
        request: HandoffRequest,
    ) -> anyhow::Result<HandoffImport> {
        let ParsedHandoff {
            table,
            blocks,
            metadata,
            prompt_tokens,
            generated_tokens,
            ticketed,
        } = parsed;
        let sampler = if ticketed {
            anyhow::ensure!(
                request.max_tokens > 1,
                "a handed-off request has no tokens left to generate"
            );
            RowSampler::resume(&request.sampling, request.feedback).map_err(anyhow::Error::msg)?
        } else {
            RowSampler::new(&request.sampling)
        };
        anyhow::ensure!(
            self.pending_import.is_none(),
            "another handoff import is in progress"
        );
        // Validate the wire budget and rebuild its phase before allocating
        // anything, so malformed per-request metadata cannot leak a newly
        // allocated decode sequence.
        let thinking = build_handoff_thinking_state(
            self.thinking_token_ids,
            request.reasoning_budget,
            request.max_tokens,
            request.thinking_enter_block_on_start,
            &generated_tokens,
        )?;
        self.reserve_import_blocks(&table)?;
        let (model, pool) = self.engine.parts_mut();
        let seq_id = allocate_handoff_sequence(pool, model, DEFAULT_PAGED_BLOCK_SIZE)?;
        let restore = match pool.begin_paged_restore(seq_id, table) {
            Ok(restore) => restore,
            Err(error) => {
                self.release_sequence_caches(seq_id);
                anyhow::bail!(error);
            }
        };

        // Merge the model's configured stop tokens (`config.json` EOS) into the
        // request sampling exactly as single-node intake and the prefill
        // handoff do. The wire sampling carries only the request's own stop
        // ids (the router sends none), and a model whose built-in
        // `eos_token_ids()` cannot see the checkpoint's EOS (MiniCPM-2B in
        // llama format loads as `Llama3Model`) would otherwise decode past
        // `</s>` until the token budget runs out (#2695).
        let sampling = merge_config_stop_tokens(request.sampling, &self.config_eos);
        let needs_history = sampling.needs_token_history();
        // Rebuild the penalty history exactly as a single-node run would have it
        // after prefill: prompt prefix (when penalties need it) plus whatever the
        // prefill node already generated.
        let mut token_history = initial_token_history(&prompt_tokens, needs_history);
        if needs_history {
            token_history.extend_from_slice(&generated_tokens);
        }
        let merged_eos = merged_eos_token_ids(
            self.engine.model().eos_token_ids(),
            &sampling.stop_token_ids,
        );
        // Seed the incremental detokenizer with everything already produced (the
        // prompt plus the handed-off tokens) so the decode node's text continues
        // from the correct boundary.
        let detok_seed: Vec<i32> = prompt_tokens
            .iter()
            .chain(generated_tokens.iter())
            .copied()
            .collect();
        let decode_state = StreamingDecodeState::new(&self.tokenizer, &detok_seed);
        let prefill_offset = prompt_tokens.len();

        let seq = Box::new(SequenceInfo {
            routed: None,
            retention: Default::default(),
            seq_id,
            state: SequenceState::Decoding,
            prompt_tokens,
            sampling,
            max_tokens: request.max_tokens,
            eos_token_ids: self.config_eos.clone(),
            // Disaggregated handoffs carry no snapshot; the scheduler
            // resolves the server default at application time (#1439).
            lora_scales: None,
            // The handoff wire format carries neither generation bound, so a
            // disaggregated request is served without them rather than with a
            // guessed value (#1477).
            bounds: GenerationBounds::default(),
            priority: RequestPriority::default(),
            logprobs_config: mlxcel_core::sampling::LogprobsConfig::default(),
            vlm_embeddings: None,
            images: Vec::new(),
            audio: Vec::new(),
            generated_tokens,
            generated_text: String::new(),
            decode_state,
            // The decode-role ingest is driven by the handoff frame, which
            // carries no string stop sequences (#126 B2c scope).
            stop_matcher: StopMatcher::default(),
            prefill_offset,
            prefill_start_offset: 0,
            already_cached_tokens: 0,
            eos_terminated: false,
            response_tx: request.response_tx,
            cancelled: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            created_at: Instant::now(),
            prefill_start: None,
            token_only: None,
            first_token_time: Some(Instant::now()),
            token_history,
            sampler,
            merged_eos,
            thinking,
            structured: None,
        });
        self.pending_import = Some(seq_id);
        Ok(HandoffImport {
            seq,
            restore,
            blocks,
            metadata,
        })
    }

    /// Make room in the block budget for `table`, its first new token, and the
    /// next token of every active row.
    fn reserve_import_blocks(&mut self, table: &PagedSequenceState) -> anyhow::Result<()> {
        let per_layer = table.layers.iter().map(|layer| {
            if layer.len == 0 {
                return 0;
            }
            let next = (layer.len + 1).div_ceil(table.block_size.max(1));
            layer.block_ids.len().max(next)
        });
        let own = PagedBlockNeed::from_layers(per_layer.collect());
        let need = |scheduler: &Self| {
            let rows = scheduler.active_batch.sequence_ids();
            own.clone() + block_reclaim::decode_block_need(scheduler, &rows, 1)
        };
        let fits = |scheduler: &Self| scheduler.has_room(&need(scheduler));
        if fits(self) {
            return Ok(());
        }
        self.discard_lookahead();
        let wanted = need(self);
        block_reclaim::reclaim_blocks(self, wanted, usize::MAX, None, false);
        anyhow::ensure!(
            fits(self),
            "the decode node's KV cache budget has no room for the handoff"
        );
        Ok(())
    }

    /// End the import in progress so that an active row gets its blocks. The
    /// import finds out at its next step.
    pub(super) fn cancel_handoff_import(&mut self) -> bool {
        let Some(id) = self.pending_import.take() else {
            return false;
        };
        tracing::warn!("handoff import of sequence {id} given up: an active row needs its blocks");
        self.release_sequence_caches(id);
        true
    }

    /// Submit a small operation to the GPU without waiting for it. That is
    /// enough for macOS to map the KV pool again, which the operation need not
    /// read. Other backends keep it mapped.
    pub(crate) fn submit_gpu_work(&self) {
        if !mlxcel_core::metal_is_available() {
            return;
        }
        #[cfg(test)]
        GPU_SUBMISSIONS.set(GPU_SUBMISSIONS.get() + 1);
        let one = mlxcel_core::from_slice_f32(&[1.0], &[1]);
        if let Err(error) = mlxcel_core::try_async_eval(&mlxcel_core::add(&one, &one)) {
            tracing::debug!("could not submit GPU work: {error}");
        }
    }

    /// Wait for the GPU work submitted before this step of the import, such as
    /// the decode step in flight. MLX reports the failure of that work to the
    /// first caller that waits and then forgets it, so the rows it belongs to
    /// end here: their next tokens would come from its results.
    fn settle_submitted_work(&mut self) -> anyhow::Result<()> {
        let settled = mlxcel_core::try_synchronize_default().map_err(|e| e.to_string());
        #[cfg(test)]
        let settled = SUBMITTED_WORK_FAILURE.take().map_or(settled, Err);
        let Err(error) = settled else {
            return Ok(());
        };
        if let Some(step) = self.decode_lookahead.take() {
            self.fail_lookahead_readback(step, None, &error);
        } else {
            // It is unknown whose work that was. A row may build on it.
            let message = self.record_eval_failure(&error);
            for id in self.active_batch.sequence_ids() {
                self.fail_sequence_with_message(id, &message);
            }
            self.eval_failures_exhausted();
        }
        self.finalize_completed();
        // The pool may have lost blocks written by earlier steps.
        anyhow::bail!("a decode step failed during the handoff import: {error}")
    }

    /// Stop tracking `id` as the import in progress. `false` if it was
    /// cancelled, which released it.
    fn take_pending_import(&mut self, id: SequenceId) -> bool {
        self.pending_import.take_if(|p| *p == id).is_some()
    }

    /// Write the next blocks of `import`, about [`STEP_BYTES`] of them, and
    /// evaluate them, so that none of the work is left to the next decode step.
    /// Returns `true` once every block is in place. After an error the import
    /// can only be aborted.
    pub(crate) fn step_handoff_import(
        &mut self,
        import: &mut HandoffImport,
    ) -> anyhow::Result<bool> {
        #[cfg(test)]
        BEFORE_STEP.with_borrow_mut(|hook| hook.iter_mut().for_each(|hook| hook()));
        let id = import.seq.seq_id;
        anyhow::ensure!(self.pending_import == Some(id), LOST_BLOCKS);
        let pool = self.engine.parts_mut().1;
        let slabs = |pool: &mlxcel_core::cache::CachePool, layer| {
            pool.paged_pool_ref().map(|p| p.slab_count(layer))
        };
        let step_bytes = step_bytes();
        let mut written = 0;
        let mut layers = None;
        while written < step_bytes
            && let Some((layer, origins)) = import.restore.next_blocks()
        {
            let (mut keys, mut values) = (Vec::new(), Vec::new());
            for origin in origins {
                let (k, v) = import.blocks.remove(&origin.as_u64()).ok_or_else(|| {
                    anyhow::anyhow!("the handoff has no contents for block {origin}")
                })?;
                written += k.data.len() + v.data.len();
                keys.push(k);
                values.push(v);
                if written >= step_bytes {
                    break;
                }
            }
            let (keys, values) = (
                reconstruct_stacked_mlx_array(&keys)?,
                reconstruct_stacked_mlx_array(&values)?,
            );
            let before = slabs(pool, layer);
            pool.restore_next_blocks(id, &mut import.restore, &keys, &values)
                .map_err(anyhow::Error::msg)?;
            layers = Some((layers.map_or(layer, |(first, _)| first), layer));
            // A new slab is filled with zeros, and it can be far larger than
            // the blocks of one step.
            if slabs(pool, layer) != before {
                break;
            }
        }
        if let Some((first, last)) = layers {
            // This must be the first wait since the decode step was submitted:
            // any other would take the error of that step and lose it.
            self.settle_submitted_work()?;
            let pool = self.engine.pool();
            let evaluated = pool
                .paged_pool_ref()
                .map_or(Ok(()), |pool| pool.try_eval_layers(first..=last));
            if let Err(error) = self.record_eval_outcome(evaluated) {
                self.eval_failures_exhausted();
                anyhow::bail!(error);
            }
        }
        Ok(import.restore.next_block().is_none())
    }

    /// Put a completely written sequence into the batch, seeded with the
    /// prefill node's token so that the next decode step feeds the right one.
    pub(crate) fn finish_handoff_import(
        &mut self,
        import: HandoffImport,
    ) -> anyhow::Result<SequenceId> {
        let HandoffImport {
            seq,
            restore,
            metadata,
            ..
        } = import;
        let id = seq.seq_id;
        anyhow::ensure!(self.take_pending_import(id), LOST_BLOCKS);
        let admitted = self.admit_import(*seq, restore, &metadata);
        if admitted.is_err() {
            self.release_sequence_caches(id);
        }
        admitted.map(|()| id)
    }

    fn admit_import(
        &mut self,
        seq: SequenceInfo,
        restore: PagedRestore,
        metadata: &CacheMetadata,
    ) -> anyhow::Result<()> {
        let pool = self.engine.parts_mut().1;
        pool.finish_paged_restore(seq.seq_id, restore)
            .map_err(anyhow::Error::msg)?;
        if let Some(caches) = pool.get_mut(seq.seq_id) {
            caches.prompt_len = metadata.prompt_len;
            caches.current_offset = metadata.current_offset;
        }
        anyhow::ensure!(
            self.lora_compatible_with_active(seq.lora_scales.as_ref()),
            "handoff decode admission failed: the active batch runs a different LoRA \
             adapter configuration"
        );
        self.active_batch
            .add(seq)
            .map_err(|e| e.context("handoff decode admission failed"))
    }

    /// Every step of an import without a pause, for a caller that has no other
    /// row to serve. See [`ParsedHandoff::parse`] for `prompt`.
    pub(crate) fn import_handoff(
        &mut self,
        payload: &Bytes,
        prompt: Option<u32>,
        request: HandoffRequest,
    ) -> anyhow::Result<SequenceId> {
        let shape = self.ensure_handoff_shape()?;
        let parsed = ParsedHandoff::parse(payload, &shape, prompt)?;
        let mut import = self.begin_handoff_import(parsed, request)?;
        loop {
            match self.step_handoff_import(&mut import) {
                Ok(true) => return self.finish_handoff_import(import),
                Ok(false) => {}
                Err(error) => {
                    self.abort_handoff_import(import);
                    return Err(error);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pool_for_tests(&mut self) -> &mut mlxcel_core::cache::CachePool {
        self.engine.parts_mut().1
    }

    /// Drop `import` with all its blocks.
    pub(crate) fn abort_handoff_import(&mut self, import: HandoffImport) {
        let id = import.seq.seq_id;
        if self.take_pending_import(id) {
            self.release_sequence_caches(id);
        }
    }
}

#[cfg(test)]
#[path = "handoff_import_tests.rs"]
mod tests;
