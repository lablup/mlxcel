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

use super::block_reclaim::PagedBlockReclaimer;
use super::prompt_cache_adopt::PrefixAdoptOutcome;
use super::*;
use crate::server::batch::generation_bounds::GenerationBounds;
use mlxcel_core::cache::PagedBlockNeed;
use mlxcel_core::prefill_plan::PrefillPlan;

impl BatchScheduler {
    /// Resolve a request's context-retention state against the server policy
    /// (#1472), mirroring b10621's slot arithmetic (`server-context.cpp`):
    /// the request's `n_keep` (falling back to `--keep`), `-1` resolved to
    /// the whole prompt, plus one for a tokenizer-prepended BOS.
    pub(super) fn resolve_sequence_retention(
        &self,
        options: &crate::server::ServerGenerateOptions,
        prompt_tokens: &[i32],
    ) -> SequenceRetention {
        // The BOS check is by content rather than by tokenizer config: the
        // sequence's token ids are what the KV window actually holds.
        let bos_prepended = self
            .tokenizer
            .bos_token_id()
            .is_some_and(|bos| prompt_tokens.first() == Some(&(bos as i32)));
        resolve_retention_values(
            self.context_retention,
            options.retention,
            prompt_tokens.len(),
            bos_prepended,
        )
    }

    // ------------------------------------------------------------------
    // Request ingestion
    // ------------------------------------------------------------------

    pub(super) fn drain_incoming_requests(&mut self) {
        loop {
            match self.request_rx.try_recv() {
                Ok(req) => {
                    if self.handle_incoming(req) {
                        self.shutdown_requested = true;
                        return;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.shutdown_requested = true;
                    return;
                }
            }
        }
    }

    /// After an idle scheduler wakes on a request, keep receiving the rest of
    /// the burst it probably belongs to, so that requests sent together are
    /// admitted together. Returns `true` when a shutdown arrived.
    ///
    /// A blocking `recv` returns on the first request of a burst, and the
    /// next tick prefilled it alone while the rest was still in flight. A
    /// closed-loop client whose requests all finish on one decode step
    /// resubmits them together, so one solo prefill kept every later wave
    /// split, with prefills interleaved into decode: on Gemma 4 31B NVFP4
    /// (B200), eight 512-token requests at c=8 (Gemma 4 sm_100 report,
    /// Step 80).
    ///
    /// The window runs while each request arrives within
    /// [`admission_coalesce_gap`] of the one before. When rows left the batch
    /// within [`BURST_COLD_AFTER`] of the wake, it also stops once it holds as
    /// many requests as rows that left within [`BURST_FINISH_SPAN`] of the
    /// last one, so a lone client, whose last batch was one row, never
    /// waits. A cold wake (nothing left recently: the first burst of a run,
    /// or after a pause) runs on the gap alone; it is the one that matters,
    /// since a first wave split there stays split. A busy scheduler needs no
    /// window, since its next drain comes a whole step after the first
    /// arrival.
    ///
    /// Used by: the `Idle` arm of [`Self::run`].
    pub(super) fn coalesce_after_idle_wake(&mut self) -> bool {
        // A zero expectation denotes a cold wake. Count only requests that
        // open a window, including the request that woke the scheduler.
        let record = |expected: Option<usize>, received: usize, depth: usize| {
            tracing::debug!(target: "mlxcel::admission_probe", expected = expected.unwrap_or(0),
                received, queue_depth = depth, "admission_wake");
        };
        let Some(gap) = admission_coalesce_gap() else {
            if tracing::enabled!(target: "mlxcel::admission_probe", tracing::Level::DEBUG) {
                record(
                    expected_burst_at(&self.recent_finishes, std::time::Instant::now()),
                    1,
                    self.prefill_queue.len(),
                );
            }
            return false;
        };
        let expected = expected_burst_at(&self.recent_finishes, std::time::Instant::now());
        self.recent_finishes.clear();
        if expected == Some(1) {
            record(expected, 1, self.prefill_queue.len());
            return false;
        }
        let rx = std::mem::replace(&mut self.request_rx, mpsc::channel().1);
        // A cold wake has no count to wait for and runs on the gap alone.
        let mut more = expected.map_or(usize::MAX, |n| n - 1);
        let initial = more;
        let mut shutdown = false;
        let ended = receive_burst(&rx, gap, |req| {
            let counts = opens_admission_window(&req);
            shutdown = self.handle_incoming(req);
            if counts {
                more -= 1;
            }
            shutdown || more == 0
        });
        self.request_rx = rx;
        record(expected, (initial - more) + 1, self.prefill_queue.len());
        // `ended` without a shutdown or a full burst is a closed channel.
        shutdown || (ended && more > 0)
    }

    /// Record `rows` sequences that left the batch this tick.
    pub(super) fn note_finished_rows(&mut self, rows: usize) {
        if rows == 0 {
            return;
        }
        let now = std::time::Instant::now();
        for _ in 0..rows {
            if self.recent_finishes.len() == MAX_RECENT_FINISHES {
                self.recent_finishes.pop_front();
            }
            self.recent_finishes.push_back(now);
        }
    }

    pub(super) fn handle_incoming(&mut self, req: ModelRequest) -> bool {
        match req {
            ModelRequest::Generate {
                prompt,
                prompt_token_ids,
                options,
                runtime,
                images,
                audio,
                videos,
                media: _,
                queue_reservation: _,
                response_tx,
                cancelled,
            } => {
                self.batch_observability.scheduler_has_work();
                let use_worker_token_bias = runtime.is_none();
                self.enqueue_request(
                    prompt,
                    prompt_token_ids,
                    options,
                    images,
                    audio,
                    videos,
                    response_tx,
                    cancelled,
                    use_worker_token_bias,
                );
                false
            }
            ModelRequest::PromptCacheWarmup { tokens, ctx } => {
                self.enqueue_prompt_cache_warmup(tokens, ctx);
                false
            }
            ModelRequest::Shutdown => {
                tracing::info!("BatchScheduler received shutdown signal");
                true
            }
        }
    }

    pub(super) fn enqueue_request(
        &mut self,
        prompt: String,
        prompt_token_ids: Option<Vec<i32>>,
        mut options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<crate::server::media::ResolvedVideo>,
        response_tx: mpsc::Sender<GenerateEvent>,
        cancelled: Arc<AtomicBool>,
        use_worker_token_bias: bool,
    ) {
        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let expanded_prompt_check =
            crate::server::model_provider::AdmissionNotification::take_expanded_check(&mut options);
        // Prefer the ids tokenized on the request-dispatch thread (issue #633);
        // fall back to scheduler-side tokenization when the dispatcher had no
        // pre-tokenizer. `tokenize_prompt_for_generation` is the shared
        // `add_special` convention so both paths are byte-identical.
        // A native chat renderer's ids reach the scheduler through
        // `prompt_token_ids` on every path that goes through
        // `ModelProvider`; this second read covers the legacy and XLA callers
        // that pass `None` there, so the rendered ids are used rather than the
        // debug string being re-tokenized (#1338).
        let prompt_token_ids =
            prompt_token_ids.or_else(|| options.pre_rendered_prompt_tokens.take());
        let mut prompt_tokens: Vec<i32> = match prompt_token_ids {
            Some(ids) => ids,
            None => match if audio.is_empty() {
                crate::server::model_provider::tokenize_prompt_for_generation(
                    &self.tokenizer,
                    &prompt,
                )
            } else {
                crate::server::model_provider::tokenize_prompt_for_generation_with_ordered_media(
                    &self.tokenizer,
                    &prompt,
                    true,
                )
            } {
                Ok(ids) => ids,
                Err(err) => {
                    let _ = response_tx
                        .send(GenerateEvent::Error(format!("Tokenization error: {err}")));
                    return;
                }
            },
        };

        // Empty-prompt guard (null/empty-cache safety):
        //
        // A zero-token prompt cannot be prefilled — the forward pass would
        // run with a `[1, 0]` input and the per-sequence KV cache would
        // remain in the `keys is None, offset == 0` state. Admitting such a
        // request into the batch could later crash the scheduler when the
        // cache is used alongside populated caches in `execute_batched_*`.
        // Mirrors the upstream `mlx-lm` `BatchKVCache.extend` null-guard
        // that refuses to pad/concatenate a cache with no tensors. VLM
        // requests may legitimately start with an empty token list (image
        // tokens are injected later by `prepare_request_vlm_embeddings`),
        // so this guard only applies to pure-text requests without images,
        // audio, or videos.
        if prompt_tokens.is_empty() && images.is_empty() && audio.is_empty() && videos.is_empty() {
            let _ = response_tx.send(GenerateEvent::Error(
                "Empty prompt: request has no input tokens to process".to_string(),
            ));
            return;
        }

        // b10621 context admission (#1472): a prompt that does not fit the
        // per-slot KV bound is refused with upstream's own wording
        // (server-context.cpp, ERROR_TYPE_EXCEED_CONTEXT_SIZE), whether or
        // not context shifting is enabled; the shift only handles growth
        // DURING decode. Before #1472 such a prompt was silently
        // front-trimmed. VLM requests are exempt for the same reason upstream
        // disables the context machinery under multimodal: their KV length is
        // the embedding count, not the text token count.
        if let Some(max) = self.context_bound().max_kv_size
            && images.is_empty()
            && audio.is_empty()
            && videos.is_empty()
            && prompt_tokens.len() >= max
        {
            let _ = response_tx.send(GenerateEvent::Error(
                crate::server::model_provider::context_exceeded_message(prompt_tokens.len(), max),
            ));
            return;
        }
        if images.is_empty()
            && audio.is_empty()
            && videos.is_empty()
            && !self.shared_budget_admits_prompt(prompt_tokens.len())
        {
            Self::send_shared_budget_rejection(
                &response_tx,
                prompt_tokens.len(),
                self.shared_kv_budget(),
            );
            return;
        }

        let mut sampling = merge_config_stop_tokens(options.sampling.clone(), &self.config_eos);

        // The request's effective token bias, composed once by the rule the
        // CLI uses too (#2169, `compose_token_bias`; its module doc records
        // the precedence).
        //
        // 1. Request bias. b10621 logit_bias (#1485): the resolved
        //    request-or-server biases merge into the map the request
        //    resolution placed on the sampling config, additively (upstream's
        //    logit-bias sampler applies entries additively), with string keys
        //    tokenized against this model's vocabulary exactly as upstream's
        //    `common_tokenize(vocab, text, false)` does.
        let mut request_bias = std::mem::take(&mut sampling.token_bias);
        if !options.logit_bias.is_empty() || !options.logit_bias_texts.is_empty() {
            for &(id, bias) in &options.logit_bias {
                request_bias.accumulate(id, bias);
            }
            for (text, bias) in &options.logit_bias_texts {
                if let Ok(ids) = self.tokenizer.encode_with_special(text, false, false) {
                    for id in ids {
                        request_bias.accumulate(id as i32, *bias);
                    }
                }
            }
        }

        // 2. Language bias. Axis B (B8): the scheduler-wide token bias applies
        //    when the request carries no bias of its own and no per-request
        //    runtime override is present. Phase 1 limitation: one policy per
        //    batch; per-request overrides via the `/v1/chat/completions`
        //    request body are deferred to B12.
        // 3. Output suppression. issue #350: the model's reserved multimodal
        //    placeholder tokens (audio / image / video span markers) are
        //    forced to -inf last and unconditionally, so suppression always
        //    wins over any bias and a placeholder id can never become the
        //    sampled argmax.
        //
        // Every source empty = an empty map, the bit-exact baseline (the
        // `is_empty()` short-circuit in the sampler keeps hot-path cost at
        // zero).
        let no_language_bias = TokenBiasMap::new();
        let language_bias = if use_worker_token_bias {
            &self.token_bias
        } else {
            &no_language_bias
        };
        sampling.token_bias =
            compose_token_bias(request_bias, language_bias, &self.model_output_suppressed);

        // XTC (Exclude Top Choices) special-token allowlist: the tokenizer's
        // newline id(s) plus every id in this request's merged end-of-sequence
        // set (built the same way EOS detection does during decode, see the
        // `merged_eos_token_ids` calls in `execute_batched_decode` and the
        // classic decode paths). Only computed when XTC is actually enabled
        // for this request — the overwhelming majority of requests leave
        // `xtc_probability == 0.0` and skip this entirely.
        if sampling.xtc_probability > 0.0 {
            let mut allowlist = self.xtc_newline_token_ids.clone();
            for id in merged_eos_token_ids(
                self.engine.model().eos_token_ids(),
                &sampling.stop_token_ids,
            ) {
                if !allowlist.contains(&id) {
                    allowlist.push(id);
                }
            }
            sampling.xtc_special_token_ids = allowlist;
        }

        // b10621 --ignore-eos / ignore_eos (#1436): upstream implements it
        // as a -inf logit bias on every end-of-generation token, so the
        // model keeps generating until the token budget or a string stop.
        // Suppressing through the shared token-bias map reproduces that
        // exactly; the EOS stop check then never fires because the id can
        // never be sampled. Opt-in only, so the common path stays bit-exact.
        // It stays outside `compose_token_bias` because the EOS set depends on
        // the request's merged stop tokens; suppression is idempotent, so
        // applying it after composition still wins over any bias.
        if options.ignore_eos {
            let eos = merged_eos_token_ids(
                self.engine.model().eos_token_ids(),
                &sampling.stop_token_ids,
            );
            sampling.token_bias.suppress_tokens(&eos);
        }

        // b10621 DRY breaker strings (#1485): derive the head map only when
        // DRY is active for this request, exactly as upstream builds its
        // breaker structures only inside an enabled DRY sampler; the scan
        // costs one vocabulary pass per distinct breaker set and is cached.
        if sampling.dry_multiplier > 0.0
            && sampling.dry_penalty_last_n != 0
            && let Some(strings) = options.dry_breaker_strings.as_ref()
            && !strings.is_empty()
        {
            sampling.dry_breaker_heads = self.dry_breaker_heads_for(strings);
        }

        let is_multimodal = !images.is_empty() || !audio.is_empty() || !videos.is_empty();

        // A count-only request (issue #1788) on a model whose media never
        // enters the token stream already knows its length; preparing the
        // media would only overwrite model-wide state in-flight decodes read.
        if options.count_prompt_only
            && is_multimodal
            && !self.engine.model().media_preparation_expands_prompt()
        {
            let _ = response_tx.send(GenerateEvent::Done(
                crate::server::model_provider::GenerationResult::prompt_count(prompt_tokens.len()),
            ));
            return;
        }

        // Experimental VLM prompt-prefix cache sharing (#124 step c). Off by
        // default; the operator opts in with `--enable-vlm-prefix-cache`. Video
        // payloads are excluded because video frame bytes are not folded into
        // the request's multimodal digest yet. Phi4MM is also excluded because
        // cache adoption cannot yet restore its per-sequence speech/vision
        // adapter mode alongside the detached KV payload.
        let vlm_sharing_ok = vlm_prefix_sharing_allowed(
            self.enable_vlm_prefix_cache,
            is_multimodal,
            !videos.is_empty(),
            matches!(self.engine.model(), LoadedModel::Phi4MMVLM(_)),
        );

        // For VLM sharing the image/audio placeholder tokens must be expanded
        // BEFORE probing the cache: `prepare_request_vlm_embeddings` rewrites
        // `prompt_tokens` into the post-injection stream the KV cache is built
        // over, and both the cache key (via the request's multimodal digest)
        // and the matched-prefix length are computed against that stream. No
        // sequence id exists yet, so a preparation error owns no sequence to
        // release, but a family may already have written its media fallback
        // slots before failing (cancellation mid-preparation), and every
        // return between here and the binds below must drop those slots
        // (issue #2625). `Some(_)` marks "prepared early"; the inner value is
        // the optional merged embeddings.
        let prepared_early = if vlm_sharing_ok {
            match prepare_request_vlm_embeddings(
                self.engine.model(),
                &mut sampling.visual_prefix_len,
                &self.tokenizer,
                &prompt,
                &mut prompt_tokens,
                &images,
                &audio,
                &videos,
                Some(self.vision_caches.as_ref()),
                options.image_soft_tokens,
                options.cache_salt_seed,
                crate::multimodal::video::VideoFrameKnobs {
                    num_frames: options.video_num_frames,
                    min_frames: options.video_min_frames,
                },
                cancelled.as_ref(),
                self.batch_observability.as_ref(),
            ) {
                Ok(emb) => Some(emb),
                Err(err) => {
                    self.engine.model().clear_vlm_fallback_state();
                    let _ = response_tx.send(GenerateEvent::Error(err.to_string()));
                    return;
                }
            }
        } else {
            None
        };

        // before allocating a fresh KV-cache slot,
        // probe the prompt-prefix cache for a reusable detached set. On a
        // hit, adopt under a brand-new SequenceId and record how many
        // leading tokens the prefill can skip. On a miss (which includes
        // feature-disabled, no ctx, and race paths), fall through to the
        // cold-allocation path below.
        //
        // Text-only requests use the cache whenever the route attached a
        // context. Multimodal requests opt in only under `vlm_sharing_ok`;
        // when they do, the adopt is restricted to a whole-entry match
        // (`require_whole_entry == is_multimodal`) so the prefilled suffix is
        // guaranteed to be the newly-appended text turn: every image/audio
        // token sits inside the matched prefix, and a different media payload
        // lands in a different digest bucket. Multimodal requests with sharing
        // off keep the legacy cold-prefill path (their pre-injection token
        // stream is not self-describing).
        // A guarded request must not restore/copy a warm snapshot while a
        // preceding request is running. Keep retained snapshots in the measured
        // resident baseline and run this request cold after final admission.
        if is_multimodal
            && !vlm_sharing_ok
            && options.prompt_cache_ctx.is_some()
            && let Some(bypass) = multimodal_cache_bypass(
                self.enable_vlm_prefix_cache,
                is_multimodal,
                !videos.is_empty(),
                matches!(self.engine.model(), LoadedModel::Phi4MMVLM(_)),
            )
        {
            bypass.log_once();
        }
        let ctx_ref = if (is_multimodal && !vlm_sharing_ok)
            || (!is_multimodal && self.request_memory_policy_enabled())
        {
            None
        } else {
            options.prompt_cache_ctx.as_ref()
        };
        let outcome = ctx_ref
            .map(|ctx| self.try_adopt_cached_prefix(ctx, &prompt_tokens, is_multimodal))
            .unwrap_or(PrefixAdoptOutcome::NoDenseLookup);
        let (seq_id, prefill_start_offset, already_cached_tokens) = match outcome.adopted() {
            Some((adopted_id, adopted_len)) => (adopted_id, adopted_len, adopted_len),
            None => {
                // Miss or feature disabled → regular allocate.
                // A dense miss is recorded only when a dense KV lookup ran
                // and adopted nothing (issue #3294). A request without a
                // cache context, a snapshot-branch decline, and a family that
                // never looks up a dense entry are not dense misses, so the
                // counter stays equal to `/v1/cache/stats` `lookups - hits`
                // plus the dense hits the scheduler declined.
                if outcome == PrefixAdoptOutcome::DenseMiss {
                    self.batch_metrics.record_prompt_cache_miss();
                }
                let seq_id = match self.allocate_sequence_state() {
                    Ok(id) => id,
                    Err(err) => {
                        tracing::warn!("Cache pool allocation failed: {err}");
                        // The early VLM-sharing preparation above already
                        // wrote this request's media state into the model's
                        // fallback slots, and no sequence will ever bind it.
                        // Left in place, the next admitted request would bind
                        // it as its own (issue #2625).
                        self.engine.model().clear_vlm_fallback_state();
                        let _ = response_tx.send(GenerateEvent::Error(
                            paged_layout::allocation_failure_message(&err),
                        ));
                        return;
                    }
                };
                (seq_id, 0, 0)
            }
        };

        // The model-side reasoning effort (#3435), set on every admitted
        // sequence (`None` is the model default) so a reused or adopted id
        // never runs at another request's level. Models that do not steer
        // ignore it. The route already validated the level; a refusal here
        // still fails only this request, before prefill.
        if let Err(err) = self
            .engine
            .model()
            .set_sequence_reasoning_effort(Some(seq_id), options.model_reasoning_effort.as_deref())
        {
            self.prompt_cache_seq_ctx.remove(&seq_id);
            self.release_sequence_caches(seq_id);
            self.engine.model().clear_vlm_fallback_state();
            let _ = response_tx.send(GenerateEvent::Error(err));
            return;
        }

        // Resolve the per-sequence input embeddings. On the VLM-sharing path
        // the tokens were already expanded above; if a prefix was adopted
        // (`prefill_start_offset > 0`) the remaining suffix is the appended
        // text turn, so the full-prompt embeddings are dropped and the suffix
        // runs through the token path (the adopted KV already holds the image
        // rows, and the MRoPE / per-layer state bound below covers the suffix
        // positions). Otherwise the request prepares embeddings here exactly as
        // before.
        let vlm_embeddings = match prepared_early {
            Some(emb) => {
                if prefill_start_offset > 0 {
                    None
                } else {
                    emb
                }
            }
            None => match prepare_request_vlm_embeddings(
                self.engine.model(),
                &mut sampling.visual_prefix_len,
                &self.tokenizer,
                &prompt,
                &mut prompt_tokens,
                &images,
                &audio,
                &videos,
                Some(self.vision_caches.as_ref()),
                options.image_soft_tokens,
                options.cache_salt_seed,
                crate::multimodal::video::VideoFrameKnobs {
                    num_frames: options.video_num_frames,
                    min_frames: options.video_min_frames,
                },
                cancelled.as_ref(),
                self.batch_observability.as_ref(),
            ) {
                Ok(emb) => emb,
                Err(err) => {
                    // Clean up the context map so a donate-back won't fire for
                    // a sequence that never reached a healthy finish.
                    self.prompt_cache_seq_ctx.remove(&seq_id);
                    self.release_sequence_caches(seq_id);
                    // Releasing the sequence drops only per-sequence entries;
                    // a partial preparation may have written the fallback
                    // slots, which no bind will now drain (issue #2625).
                    self.engine.model().clear_vlm_fallback_state();
                    let _ = response_tx.send(GenerateEvent::Error(err.to_string()));
                    return;
                }
            },
        };

        if let Some(mut check) = expanded_prompt_check
            && !check.check(prompt_tokens.len())
        {
            self.engine
                .model()
                .discard_prepared_vlm_embeddings(vlm_embeddings);
            self.prompt_cache_seq_ctx.remove(&seq_id);
            self.release_sequence_caches(seq_id);
            self.engine.model().clear_vlm_fallback_state();
            let _ = response_tx.send(GenerateEvent::Error(check.message(prompt_tokens.len())));
            return;
        }

        // The unsigned server default represents full history with i32::MAX.
        // Once a visual-prefix request is bounded, use the sampler's incremental
        // full-history path instead of sorting the entire OCR output on each step.
        if sampling.visual_prefix_len > 0 && sampling.penalty_last_n == i32::MAX {
            sampling.penalty_last_n = -1;
        }

        if let Err(err) = self
            .engine
            .model()
            .validate_generation_length(prompt_tokens.len(), options.max_tokens)
        {
            self.prompt_cache_seq_ctx.remove(&seq_id);
            self.release_sequence_caches(seq_id);
            self.engine.model().clear_vlm_fallback_state();
            let _ = response_tx.send(GenerateEvent::Error(err.to_string()));
            return;
        }

        // mlx-vlm PR #1095: per-sequence MRoPE alignment.
        //
        // The Qwen VL families (with GLM-4V and Cohere Compass), Qwen3-Omni,
        // PaddleOCR-VL, ERNIE-4.5-MoE-VL and Hunyuan-VL compute the MRoPE
        // position-id tensor and `rope_deltas` scalar inside
        // `prepare_request_vlm_embeddings` (it runs the vision encoder and
        // writes the result to the text model's fallback slot). Without
        // binding that state to *this* sequence id, concurrent requests and
        // the next text-only request would decode with the previous VL
        // row's positions (#2634). Bind unconditionally for those models;
        // the call is a no-op for everything else.
        self.engine
            .model()
            .bind_qwen_vl_mrope_state_to_sequence(seq_id);

        // per-sequence `per_layer_inputs` for Gemma 4
        // E2B/E4B. `prepare_request_vlm_embeddings` writes the
        // freshly built tensor to the VL model's fallback slot;
        // this call drains the slot into a per-`SequenceId` map so a
        // burst of Gemma 4 VLM requests in a single drain tick cannot
        // have one row consume another row's tensor. No-op for
        // everything that is not a Gemma 4 VLM.
        self.engine
            .model()
            .bind_gemma4_per_layer_inputs_to_sequence(seq_id);

        // Same for Llama 3.2 Vision (#2567): `prepare_request_vlm_embeddings`
        // stashes the request's cross-attention states in the model's
        // fallback slot; bind them to this sequence before another request
        // in the same drain tick overwrites the slot, and so a text-only
        // request never attends to a previous request's image. No-op for
        // everything else.
        self.engine
            .model()
            .bind_mllama_image_state_to_sequence(seq_id);

        // Same lifecycle invariant for Falcon-OCR: the prefill state
        // (temporal positions, spatial coordinates, rope delta) is
        // written to a fallback slot during embedding preparation and
        // must be bound to this sequence before another request in the
        // same drain tick overwrites it. No-op for everything else.
        self.engine
            .model()
            .bind_falcon_ocr_state_to_sequence(seq_id);

        // Issue #85: same lifecycle invariant for Gemma 3n VLM. The
        // legacy `Gemma3nVLModel.cached_per_layer_inputs` cell was a
        // single fallback slot with no per-sequence binding; under a
        // burst of Gemma 3n VLM requests the next prepare would
        // overwrite the slot before the first prefill consumed it (or
        // panic on `Option::unwrap` when the timing flipped). The
        // call below is a no-op for everything that is not a
        // Gemma 3n VLM.
        self.engine
            .model()
            .bind_gemma3n_per_layer_inputs_to_sequence(seq_id);

        // A count-only request (issue #1788) ends here: `prompt_tokens` is now
        // the post-expansion stream a prefill would run over, which is the
        // figure a generation reports as `prompt_tokens`. Closing the sequence
        // releases the per-sequence model state the binds above just attached,
        // so nothing it prepared can reach another request.
        if options.count_prompt_only {
            self.engine
                .model()
                .discard_prepared_vlm_embeddings(vlm_embeddings);
            self.prompt_cache_seq_ctx.remove(&seq_id);
            self.release_sequence_caches(seq_id);
            let _ = response_tx.send(GenerateEvent::Done(
                crate::server::model_provider::GenerationResult::prompt_count(prompt_tokens.len()),
            ));
            return;
        }

        let decode_state = StreamingDecodeState::new(&self.tokenizer, &prompt_tokens);

        // resolve the effective thinking-token budget for this
        // sequence from the per-request override + server default. The route
        // layer supplies `thinking_enter_block_on_start` as `true` when the
        // rendered prompt primes `<think>` (chat endpoints) and `false` for
        // raw text endpoints.
        let thinking = self.build_thinking_state(
            options.reasoning_budget,
            options.thinking_enter_block_on_start,
            options.thinking_primed_close.as_deref(),
            options.reasoning_control.clone(),
            // b10621 `--reasoning-budget-message` (#1470): tokenized here,
            // where the model's vocabulary lives, and memoised so a configured
            // message costs one encode for the life of the scheduler rather
            // than one per request.
            self.forced_reasoning_message(options.reasoning_budget_message.as_deref()),
        );

        // Record the per-request prompt-cache context so the donate-back
        // path can compose the insert key without reaching back into the
        // HTTP layer. Only stored when the feature is active and the
        // request actually carried a context — otherwise the map stays
        // empty and the donate-back short-circuits. Multimodal requests are
        // stored only when VLM sharing is enabled (#124 step c); otherwise
        // they keep opting out of the cache entirely.
        if !self.request_memory_policy_enabled()
            && self.prompt_cache_active()
            && (!is_multimodal || vlm_sharing_ok)
            && let Some(mut ctx) = options.prompt_cache_ctx.clone()
        {
            self.resolve_history_boundary(&mut ctx, &prompt_tokens, is_multimodal);
            if ctx
                .history_prefix_tokens
                .as_ref()
                .is_some_and(|history| !history.is_empty() && prefill_start_offset >= history.len())
            {
                self.prompt_cache_boundary_adopted.insert(seq_id);
            }
            ctx.snapshot_lineage = self
                .prompt_cache_adopted_lineage
                .remove(&seq_id)
                .unwrap_or_default();
            self.prompt_cache_seq_ctx.insert(seq_id, ctx);
            self.install_sliding_anchors(seq_id, prompt_tokens.len());
        }

        // A cache hit never adopts the whole prompt: `try_adopt_cached_prefix`
        // stops one token short (`whole_prompt_reuse_cap`, #1760) so the
        // prefill's forward over the last prompt token lands on a cache that
        // does not already hold it. Backing the prefill cursor off here
        // instead, as this guard used to, left the restored cache holding all
        // `len` tokens and then appended the last one a second time. The
        // guard stays as a backstop for the sampler (prefill must forward at
        // least one token), and a hit reaching it is a broken invariant.
        let prefill_start_offset =
            if prefill_start_offset >= prompt_tokens.len() && !prompt_tokens.is_empty() {
                tracing::warn!(
                    seq_id = %seq_id,
                    adopted = prefill_start_offset,
                    prompt_len = prompt_tokens.len(),
                    "prompt-cache adopt covered the entire prompt, which the reuse cap \
                     should prevent; re-running the last token on top of the adopted cache"
                );
                prompt_tokens.len() - 1
            } else {
                prefill_start_offset
            };

        let retention = self.resolve_sequence_retention(&options, &prompt_tokens);

        let sampler = RowSampler::new(&sampling);
        let seq = SequenceInfo {
            routed: None,
            retention,
            seq_id,
            state: SequenceState::Queued,
            prompt_tokens,
            sampling,
            max_tokens: options.max_tokens,
            eos_token_ids: self.config_eos.clone(),
            priority: options.priority,
            lora_scales: options.lora_scales.clone(),
            logprobs_config: options.logprobs,
            vlm_embeddings,
            images,
            audio,
            generated_tokens: Vec::new(),
            generated_text: String::new(),
            decode_state,
            // Honor the request's string stop sequences on the MLX serving path
            // (issue #1466). Empty / absent leaves the matcher inactive, in
            // which case every decoded piece is emitted verbatim.
            stop_matcher: StopMatcher::new(options.stop_sequences.clone().unwrap_or_default()),
            // b10621 `n_indent` / `t_max_predict_ms` (#1477). Inert, and free,
            // for a request that sent neither.
            bounds: GenerationBounds::new(options.n_indent, options.t_max_predict_ms),
            prefill_offset: 0,
            prefill_start_offset,
            already_cached_tokens,
            eos_terminated: false,
            response_tx,
            cancelled,
            created_at: Instant::now(),
            prefill_start: None,
            first_token_time: None,
            token_only: None,
            token_history: Vec::new(),
            sampler,
            merged_eos: Vec::new(),
            thinking,
            // forward the structured-output constraint built by
            // the route layer so the per-step sampling path can consult it.
            structured: options.structured.clone(),
        };

        // External prefix tier (issue #3699): a request the store might
        // extend past its local hit waits for the restore off the queue. With
        // the tier off this returns the sequence untouched.
        let Some(seq) = self.park_for_external_prefix(seq) else {
            return;
        };
        self.enqueue_built_sequence(seq);
    }

    // ------------------------------------------------------------------
    // Scheduling decision
    // ------------------------------------------------------------------

    /// Snapshot the scheduler state the tick policy reads.
    ///
    /// `should_preempt()` is evaluated eagerly here, where the pre-#908
    /// `decide_action` reached it only inside one branch. That is safe and
    /// cheap: it takes `&self` and mutates nothing, so hoisting it cannot
    /// change behaviour, and it returns on the first condition
    /// (`!self.enable_preemption`) unless `--enable-preemption` is on, which is
    /// off by default. Even enabled it is O(active batch), bounded by
    /// `--parallel`, which is why `decide_action_is_o1_regardless_of_queue_size`
    /// still holds.
    pub(super) fn tick_state(&self) -> TickState {
        TickState {
            speculative_pending: self.speculative_slice.is_some()
                || !self.speculative_slice_backlog.is_empty(),
            speculative_yielded: self.speculative_slice_yielded,
            chunked_prefill_in_progress: self.chunked_prefill_seq.is_some(),
            active_is_empty: self.active_batch.is_empty(),
            active_is_full: self.active_batch.is_full(),
            queue_is_empty: self.prefill_queue.is_empty(),
            should_preempt: self.should_preempt(),
            mixed_step_enabled: self.mixed_step_enabled,
            decode_ticks_since_prefill_grant: self.decode_ticks_since_prefill_grant,
            prefill_grant_interval: self.prefill_grant_interval,
        }
    }

    /// Determine the next action. Runs in O(1) time.
    ///
    /// The policy itself lives in
    /// [`decide_tick`](crate::server::batch::tick_policy::decide_tick), a pure function over
    /// [`TickState`]; this method only snapshots the state and attaches the
    /// active sequence ids that `Decode` and `MixedStep` carry. The split
    /// exists because the unit tests used to re-implement the policy locally
    /// and drifted from it, which is how the chunked-prefill starvation
    /// documented in ADR 0005 stayed hidden behind a test named
    /// `chunked_prefill_interleaving_pattern` (issue #908).
    ///
    /// Behaviour is unchanged from before issue #908 unless `MLXCEL_MIXED_STEP`
    /// is set or the issue #1011 fairness grant fires.
    /// `tick_policy_tests::default_policy_differs_from_pre_908_only_where_the_grant_fires`
    /// characterises both directions of that divergence over the complete
    /// 128-state boolean space, and
    /// `grant_disabled_is_identical_to_the_pre_908_policy` pins the
    /// `--prefill-grant-interval 0` escape hatch as byte-identical to the old
    /// arbitration.
    ///
    /// This is the ONLY place the #1011 fairness ledger is written, and it is
    /// written from the value the policy returned alongside the choice, so the
    /// counter cannot drift out of step with the arbitration it feeds. Taking
    /// `&mut self` for that write is what makes forgetting it impossible: there
    /// is no way to obtain a choice without also obtaining, and storing, its
    /// successor counter.
    pub(super) fn decide_action(&mut self) -> BatchSchedulerAction {
        tracing::debug!(
            active = self.active_batch.len(),
            queued = self.prefill_queue.len(),
            chunked_in_progress = self.chunked_prefill_seq.is_some(),
            speculative_slice = self.speculative_slice.is_some(),
            slice_backlog = self.speculative_slice_backlog.len(),
            prefill_grant_wait = self.decode_ticks_since_prefill_grant,
            "scheduler tick"
        );
        // Issue #3670: with `--max-num-batched-tokens` engaged the budgeted
        // planner owns the tick; unset, this is `decide_tick` itself.
        let budget = self.budget_state();
        let decision = match decide_scheduler_tick(&self.tick_state(), budget.as_ref()) {
            SchedulerTick::Classic(decision) => decision,
            SchedulerTick::Budgeted(step) => return self.budgeted_action(step),
        };
        // A granted tick is one the parked prefill took from a live decode
        // batch. Count it before the action runs, from the arbitration itself,
        // so the counter answers "did the fairness policy engage" and not
        // "did a chunk happen to run"; the ordinary drained-batch continuation
        // must not move it or it stops being a dispatch proof.
        if decision.choice == TickChoice::Prefill
            && self.chunked_prefill_seq.is_some()
            && !self.active_batch.is_empty()
        {
            self.batch_observability.record_prefill_grant();
        }
        self.decode_ticks_since_prefill_grant = decision.decode_ticks_since_prefill_grant;
        match decision.choice {
            TickChoice::SpeculativeRound => BatchSchedulerAction::SpeculativeRound,
            TickChoice::Decode => BatchSchedulerAction::Decode(self.active_batch.sequence_ids()),
            TickChoice::MixedStep => {
                BatchSchedulerAction::MixedStep(self.active_batch.sequence_ids())
            }
            TickChoice::Prefill => BatchSchedulerAction::Prefill(SequenceId::from_raw(0)),
            TickChoice::Idle => BatchSchedulerAction::Idle,
        }
    }

    /// Check if preemption should occur: batch is full, preemption is
    /// enabled, and a higher-priority request is waiting.
    pub(super) fn should_preempt(&self) -> bool {
        if !self.enable_preemption || !self.active_batch.is_full() {
            return false;
        }
        // Only preempt if waiting request has higher priority than some
        // active sequence.
        let waiting_priority = match self.prefill_queue.peek_priority() {
            Some(p) => p,
            None => return false,
        };
        // Find the lowest-priority active sequence
        let min_active_priority = self
            .active_batch
            .iter_min_priority()
            .unwrap_or(RequestPriority::High);

        waiting_priority > min_active_priority
    }

    // ------------------------------------------------------------------
    // Paged KV block-budget admission (#122 b2)
    // ------------------------------------------------------------------

    /// Estimate the pool blocks a sequence's prefill will pin: one block per
    /// `block_size` prompt tokens, per layer. Returns 0 when there is no paged
    /// pool (the budget gate is then a no-op for this model).
    pub(super) fn estimate_prefill_blocks(&self, prompt_len: usize) -> usize {
        match self.engine.pool().paged_block_size() {
            Some(block_size) if block_size > 0 => prompt_len
                .div_ceil(block_size)
                .saturating_mul(self.engine.model().num_layers()),
            _ => 0,
        }
    }

    /// Pool blocks `seq`'s prefill will mint (issue #2088). A sequence that
    /// adopted a cached prefix at enqueue already holds that prefix's blocks,
    /// and they count as live, so charging the whole prompt counted them twice:
    /// a request whose adopted prefix exceeded half the budget could never be
    /// admitted, even into an empty batch. The charge is the suffix measured
    /// from the sequence's paged state, and at least one block per layer after
    /// an adoption, because a hit covering the whole prompt re-runs its last
    /// token into the shared tail block, which forks it. Falls back to the
    /// whole-prompt estimate for a sequence without paged state. The batched
    /// window keeps the peek-based estimate: over-charging there only ends the
    /// window early and routes the head through this gate.
    pub(super) fn prefill_block_need(&self, seq: &SequenceInfo) -> usize {
        let estimate = self.estimate_prefill_blocks(seq.prompt_tokens.len());
        if estimate == 0 {
            return 0;
        }
        let Some(suffix) = self
            .engine
            .pool()
            .paged_blocks_to_reach(seq.seq_id, seq.prompt_tokens.len())
        else {
            return estimate;
        };
        if seq.already_cached_tokens > 0 {
            suffix.max(self.engine.model().num_layers())
        } else {
            suffix
        }
    }

    /// [`Self::prefill_block_need`] with the slab rows of each layer (issue
    /// #4314), `max_piece` being the most positions one forward writes.
    pub(super) fn prefill_need(&self, seq: &SequenceInfo, max_piece: usize) -> PagedBlockNeed {
        let blocks = self.prefill_block_need(seq);
        let total_len = seq.prompt_tokens.len();
        let rows = self
            .engine
            .pool()
            .paged_need_to_reach(seq.seq_id, total_len, max_piece)
            .unwrap_or_default();
        rows.rows_only() + blocks.into()
    }

    /// The most positions one forward of `seq`'s classic prefill writes, pads
    /// included, whichever chunk its later ticks pick. Computed only when slab
    /// rows are limited; the block count does not depend on it.
    pub(super) fn largest_prefill_piece(&self, seq: &SequenceInfo) -> usize {
        if !self.engine.pool().paged_slabs_limited() {
            return usize::MAX;
        }
        let largest = |plan: &PrefillPlan| plan.pieces().iter().map(|p| p.padded_len).max();
        let plan = self.prefill_plan_for(seq);
        // A prompt that chunks may run its later pieces at the idle chunk.
        let idle = (!plan.is_single_pass()).then(|| {
            largest(&self.prefill_plan_for_with_chunk(seq, self.prefill_chunk_policy.alone))
        });
        largest(&plan).max(idle.flatten()).unwrap_or(usize::MAX)
    }

    /// Whether another queued request holds a cached prefix it cannot give
    /// back (a multimodal one) and runs before `id`, which holds none: `id` can
    /// then wait for it. Two such holders do not wait for each other, so each
    /// of them runs or fails at its turn.
    fn queued_prefix_runs_before(&self, id: SequenceId) -> bool {
        let holds = |seq: &SequenceInfo| seq.already_cached_tokens > 0;
        let Some(own) = self.prefill_queue.iter().find(|seq| seq.seq_id == id) else {
            return false;
        };
        !holds(own)
            && self
                .prefill_queue
                .iter()
                .any(|seq| holds(seq) && seq.priority >= own.priority)
    }

    /// Whether anything in flight may still give KV blocks back, so that a
    /// request without room should wait rather than fail.
    fn kv_release_pending(&self) -> bool {
        !self.active_batch.is_empty()
            || self.chunked_prefill_seq.is_some()
            || self.speculative_slice.is_some()
            || !self.speculative_slice_backlog.is_empty()
            || self.external_prefix_parked() > 0
            || self.pending_import.is_some()
    }

    /// Paged pool blocks a new prefill may still pin without reclaiming, or
    /// `None` when no block budget is configured. Before the pool is created
    /// nothing is allocated, so the whole budget is free. The admission
    /// watermark (issue #2088) is already taken off, so the single-sequence
    /// gate and the batched-prefill window charge against the same figure.
    pub(super) fn paged_prefill_room(&self) -> Option<usize> {
        let total = self.engine.pool().paged_block_budget()?;
        let free = self.available_paged_blocks().unwrap_or(total);
        Some(free.saturating_sub(self.paged_admission_headroom()))
    }

    /// Paged block-budget admission gate. Returns `Some(seq)` to proceed with
    /// the prefill, or `None` when the sequence was deferred (re-queued for a
    /// later tick once decodes free blocks) or rejected (it cannot fit the whole
    /// budget). A no-op (`Some(seq)`) when no budget is configured.
    pub(super) fn admit_paged_prefill(&mut self, seq: SequenceInfo) -> Option<SequenceInfo> {
        // Opt-in: no budget configured ⇒ admit (default unbounded behaviour).
        let total = match self.engine.pool().paged_block_budget() {
            Some(t) => t,
            None => return Some(seq),
        };
        let max_piece = self.largest_prefill_piece(&seq);
        let need = self.prefill_need(&seq, max_piece);
        if need.is_zero() {
            return Some(seq); // no paged pool, or nothing left to write
        }
        // If it cannot fit the entire budget, reject — deferring forever would
        // wedge the queue behind a request that can never run.
        if need.blocks > total {
            self.abort_sequence(
                seq,
                &format!(
                    "prompt needs {} KV blocks, exceeding the {total}-block KV cache budget",
                    need.blocks
                ),
            );
            return None;
        }
        // The same for a prompt one layer's slab cannot hold (issue #4314).
        let prompt_len = seq.prompt_tokens.len();
        if !self
            .engine
            .pool()
            .paged_slabs_could_hold([(seq.seq_id, prompt_len, max_piece)])
        {
            self.abort_sequence(
                seq,
                &format!(
                    "prompt of {prompt_len} tokens exceeds the KV cache budget: its KV does not fit the memory planned for one layer, and the {total}-block budget leaves no room to add more"
                ),
            );
            return None;
        }
        // Acquirable blocks minus the admission watermark (issue #2088).
        if need.blocks <= self.paged_prefill_room().unwrap_or(total)
            && self.has_row_room(&(need.clone() + self.paged_admission_reserve()))
        {
            return Some(seq);
        }
        if self.reclaim_paged_blocks(&seq, max_piece) {
            return Some(seq);
        }
        // Still no room (or no room beyond the watermark): defer to a later
        // tick. Decodes in flight free blocks as their sequences finish, and
        // the watermark lifts once the batch is empty; this request retries.
        // It was admitted once, so a queue that filled up since takes it back.
        let seq_id = seq.seq_id;
        self.prefill_queue.enqueue_readmitted(seq);
        // With nothing in flight only prefixes adopted by queued requests, this
        // one's included, can still give blocks back. Without one, waiting
        // would never end.
        if !self.kv_release_pending()
            && !self.drop_queued_adoption()
            && !self.queued_prefix_runs_before(seq_id)
            && let Some(seq) = self.prefill_queue.remove(seq_id)
        {
            self.abort_sequence(
                seq,
                &format!(
                    "KV cache budget exhausted: no room for a prompt of {prompt_len} tokens in the {total}-block KV cache budget"
                ),
            );
        }
        None
    }
}

/// How close to the last departure a row must leave to count toward the
/// burst [`BatchScheduler::coalesce_after_idle_wake`] expects: a wave of
/// equal-length requests finishes on one decode step, or on a few adjacent
/// ones when admission split it.
pub(super) const BURST_FINISH_SPAN: std::time::Duration = std::time::Duration::from_millis(50);

/// How long after the last departure a wake still expects that burst; later
/// wakes are cold.
pub(super) const BURST_COLD_AFTER: std::time::Duration = std::time::Duration::from_secs(1);

/// The burst a wake at `now` expects: [`expected_burst`] while the last
/// departure is within [`BURST_COLD_AFTER`], else `None` (cold).
pub(super) fn expected_burst_at(
    finishes: &std::collections::VecDeque<std::time::Instant>,
    now: std::time::Instant,
) -> Option<usize> {
    let last = *finishes.back()?;
    (now.saturating_duration_since(last) <= BURST_COLD_AFTER).then(|| expected_burst(finishes))
}

/// Departures kept for [`expected_burst`]; a burst larger than this is
/// awaited as this many.
pub(super) const MAX_RECENT_FINISHES: usize = 256;

/// The rows in `finishes` (oldest first) that left within
/// [`BURST_FINISH_SPAN`] of the last one.
pub(super) fn expected_burst(finishes: &std::collections::VecDeque<std::time::Instant>) -> usize {
    let Some(&last) = finishes.back() else {
        return 0;
    };
    finishes
        .iter()
        .rev()
        .take_while(|&&t| last.duration_since(t) <= BURST_FINISH_SPAN)
        .count()
}

/// The longest silence [`BatchScheduler::coalesce_after_idle_wake`] waits for
/// the next request of a burst; `None` turns the window off.
/// `MLXCEL_ADMISSION_COALESCE_US` sets it in microseconds (`0` is off); the
/// default, 5 ms, kept the c=8 waves whole in every run where 2 ms lost
/// half of them (Step 80).
pub(super) fn admission_coalesce_gap() -> Option<std::time::Duration> {
    static GAP: std::sync::LazyLock<Option<std::time::Duration>> = std::sync::LazyLock::new(|| {
        parse_admission_coalesce_us(
            std::env::var("MLXCEL_ADMISSION_COALESCE_US")
                .ok()
                .as_deref(),
        )
    });
    *GAP
}

/// [`admission_coalesce_gap`]'s rule: unset takes the default, `0` turns the
/// window off, and anything unparsable keeps the default.
pub(super) fn parse_admission_coalesce_us(value: Option<&str>) -> Option<std::time::Duration> {
    const DEFAULT_US: u64 = 5_000;
    let us = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_US);
    (us > 0).then(|| std::time::Duration::from_micros(us))
}

/// Whether `req` opens the idle-wake admission window and counts toward its
/// burst. A prompt-cache warm-up does neither: the HTTP side sends one as each
/// request completes, so a closed-loop client's warm-ups reach the idle
/// scheduler a few milliseconds before its next requests. Counted, they used
/// up the window and the finished-row count, and the real burst then woke
/// cold and waited out the whole gap (Gemma 4 sm_100 report, Step 83).
pub(super) fn opens_admission_window(req: &ModelRequest) -> bool {
    matches!(req, ModelRequest::Generate { .. })
}

/// Receive from `rx` while each message arrives within `gap` of the one
/// before, for at most four gaps in all, handing each to `handle`. Returns
/// `true` when `handle` asks to stop or the channel closed.
pub(super) fn receive_burst<T>(
    rx: &mpsc::Receiver<T>,
    gap: std::time::Duration,
    handle: impl FnMut(T) -> bool,
) -> bool {
    receive_burst_with(
        gap,
        std::time::Instant::now,
        |wait| rx.recv_timeout(wait),
        handle,
    )
}

// Keep the clock and timed receive together at the boundary so tests can
// advance through a burst without depending on two threads being scheduled.
fn receive_burst_with<T>(
    gap: std::time::Duration,
    now: impl Fn() -> std::time::Instant,
    mut recv: impl FnMut(std::time::Duration) -> Result<T, mpsc::RecvTimeoutError>,
    mut handle: impl FnMut(T) -> bool,
) -> bool {
    let deadline = now() + gap * 4;
    loop {
        let current = now();
        if current >= deadline {
            return false;
        }
        match recv(gap.min(deadline - current)) {
            Ok(msg) => {
                if handle(msg) {
                    return true;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => return false,
            Err(mpsc::RecvTimeoutError::Disconnected) => return true,
        }
    }
}

#[cfg(test)]
#[path = "admission_coalesce_tests.rs"]
mod admission_coalesce_tests;
