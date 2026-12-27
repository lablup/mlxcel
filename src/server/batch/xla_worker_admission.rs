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

//! Request admission and asynchronous image-preprocessing completion.

use std::time::Duration;

use super::super::xla_audio_preprocess::{
    AudioPreparedRequest, AudioPreprocessJob, AudioPreprocessOutcome, AudioPreprocessResult,
    AudioQueueError,
};
use super::super::xla_preprocess::{
    ImagePreprocessJob, ImagePreprocessOutcome, ImagePreprocessResult, PreparedImagePrefill,
};
use super::*;
use crate::audio::{AudioEncodedClip, AudioSourceKind};

pub(super) fn validate_xla_output_features(logprobs: bool, structured: bool) -> Result<(), String> {
    if logprobs {
        return Err(
            "the OpenXLA backend does not support logprobs (no logit readback)".to_string(),
        );
    }
    if structured {
        return Err(
            "the OpenXLA backend does not support constrained decoding (JSON-schema or GBNF \
             grammar output); run the MLX serving path"
                .to_string(),
        );
    }
    Ok(())
}

/// Reject active MLX-only samplers before converting to XLA `SampleParams`,
/// which cannot represent them.
pub(super) fn validate_xla_sampler_surfaces(options: &ServerGenerateOptions) -> Result<(), String> {
    let sampling = &options.sampling;
    if sampling.effective_mirostat() != 0 {
        return Err(
            "the OpenXLA backend does not support mirostat sampling; run the MLX serving path"
                .to_string(),
        );
    }
    if sampling.needs_extended_chain() {
        return Err(
            "the OpenXLA backend does not support dynamic temperature, adaptive-p, or min_keep; run the MLX serving path"
                .to_string(),
        );
    }
    // Greedy sampling skips the three row filters, but XTC can still
    // change which token wins the argmax.
    for (active, name) in [
        (sampling.effective_top_n_sigma() > 0.0, "top_n_sigma"),
        (sampling.effective_typical_p() < 1.0, "typical_p"),
        (sampling.effective_p_less(), "p_less"),
        (
            sampling.xtc_probability > 0.0 && sampling.xtc_threshold <= 0.5,
            "xtc_probability",
        ),
    ] {
        if active {
            return Err(format!(
                "the OpenXLA backend does not support {name}; run the MLX serving path"
            ));
        }
    }
    // The bias pairs and breaker strings are still on the options at
    // admission time (the MLX scheduler merges/derives them at its own
    // enqueue); check them there.
    if !options.logit_bias.is_empty() || !options.logit_bias_texts.is_empty() {
        return Err(
            "the OpenXLA backend does not support logit_bias (no token-bias path); run the MLX serving path"
                .to_string(),
        );
    }
    if sampling.dry_multiplier > 0.0
        && sampling.dry_penalty_last_n != 0
        && options
            .dry_breaker_strings
            .as_ref()
            .is_some_and(|strings| !strings.is_empty())
    {
        return Err(
            "the OpenXLA backend does not support string DRY sequence breakers; run the MLX serving path or send token-id breakers"
                .to_string(),
        );
    }
    Ok(())
}

/// `--ignore-eos` / `ignore_eos` is implemented as a token-bias suppression
/// on the MLX scheduler path (#1436); the XLA sampler carries no token bias,
/// so a request that asked for it must fail loudly instead of stopping at
/// EOS anyway.
pub(super) fn validate_xla_ignore_eos(ignore_eos: bool) -> Result<(), String> {
    if ignore_eos {
        return Err(
            "the OpenXLA backend does not support ignore_eos (no token-bias path); \
             run the MLX serving path to suppress end-of-generation tokens"
                .to_string(),
        );
    }
    Ok(())
}

impl<E: XlaServingEngine> XlaServeWorker<E> {
    /// Validate, tokenize, and submit one request. Images enter the bounded
    /// preprocessing stage; text reaches the engine directly.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit(
        &mut self,
        prompt: String,
        prompt_token_ids: Option<Vec<i32>>,
        options: ServerGenerateOptions,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        videos: Vec<crate::server::media::ResolvedVideo>,
        media: MediaRequestMetadata,
        response_tx: mpsc::Sender<GenerateEvent>,
        cancelled: Arc<AtomicBool>,
    ) {
        self.batch_observability.scheduler_has_work();
        if let Err(error) = media.validate_xla_raw_counts_with_audio(
            images.len(),
            audio.len(),
            videos.len(),
            self.audio_preprocessor.is_some(),
        ) {
            let _ = response_tx.send(GenerateEvent::Error(error));
            return;
        }
        if let Err(error) =
            validate_xla_output_features(options.logprobs.enabled, options.structured.is_some())
                .and_then(|()| validate_xla_sampler_surfaces(&options))
        {
            let _ = response_tx.send(GenerateEvent::Error(error));
            return;
        }
        if let Err(error) = validate_xla_ignore_eos(options.ignore_eos) {
            let _ = response_tx.send(GenerateEvent::Error(error));
            return;
        }
        let uses_phi4mm_media =
            self.phi4mm_media_preprocessor && (!images.is_empty() || !audio.is_empty());
        let prompt_tokens = if !uses_phi4mm_media {
            match prompt_token_ids {
                Some(tokens) => tokens,
                None => {
                    let add_special = !self.tokenizer.prompt_carries_bos(&prompt);
                    match self.tokenizer.encode(&prompt, add_special) {
                        Ok(ids) => ids.into_iter().map(|token| token as i32).collect(),
                        Err(error) => {
                            let _ = response_tx
                                .send(GenerateEvent::Error(format!("Tokenization error: {error}")));
                            return;
                        }
                    }
                }
            }
        } else if let Some(tokens) = prompt_token_ids {
            let image_placeholders = tokens
                .iter()
                .filter(|&&token| token == crate::phi4_siglip_prompt::PHI4_SIGLIP_IMAGE_TOKEN_INDEX)
                .count();
            let audio_placeholders = tokens
                .iter()
                .filter(|&&token| token == crate::phi4mm_prompt::PHI4MM_AUDIO_TOKEN_ID)
                .count();
            if image_placeholders != images.len() || audio_placeholders != audio.len() {
                let _ = response_tx.send(GenerateEvent::Error(format!(
                    "Phi4MM token ids contain {image_placeholders} image/{audio_placeholders} \
                     audio placeholders for {}/{} inputs",
                    images.len(),
                    audio.len(),
                )));
                return;
            }
            tokens
        } else {
            let mut tokenization_error = None;
            let prepared = crate::phi4mm_prompt::prepare_phi4mm_prompt_tokens(
                &prompt,
                images.len(),
                audio.len(),
                |text, add_special| match self.tokenizer.encode(text, add_special) {
                    Ok(tokens) => tokens.into_iter().map(|token| token as i32).collect(),
                    Err(error) => {
                        tokenization_error = Some(error.to_string());
                        Vec::new()
                    }
                },
            );
            if let Some(error) = tokenization_error {
                let _ =
                    response_tx.send(GenerateEvent::Error(format!("Tokenization error: {error}")));
                return;
            }
            match prepared {
                Ok(prepared) => prepared.tokens,
                Err(error) => {
                    let _ = response_tx.send(GenerateEvent::Error(format!(
                        "Phi4MM prompt normalization failed: {error}"
                    )));
                    return;
                }
            }
        };
        #[cfg(feature = "xla-diagnostics")]
        if !uses_phi4mm_media
            && !images.is_empty()
            && let Err(error) = validate_reference_prompt_tokens_from_env(&prompt_tokens)
        {
            let _ = response_tx.send(GenerateEvent::Error(error));
            return;
        }
        let params = sample_params(&options);
        let stop_sequences = options.stop_sequences.unwrap_or_default();
        let start = Instant::now();

        if uses_phi4mm_media {
            let Some(stage) = self.audio_preprocessor.as_ref() else {
                let _ = response_tx.send(GenerateEvent::Error(
                    "the loaded OpenXLA model/runtime bundle does not support Phi4MM media input"
                        .to_string(),
                ));
                return;
            };
            let Some(policy) = self.audio_policy else {
                let _ = response_tx.send(GenerateEvent::Error(
                    "the OpenXLA audio preprocessing policy is unavailable".to_string(),
                ));
                return;
            };
            let Some(next_job_id) = self.next_audio_job_id.checked_add(1) else {
                let _ = response_tx.send(GenerateEvent::Error(
                    "OpenXLA audio preprocessing request id overflowed".to_string(),
                ));
                return;
            };
            let job_id = self.next_audio_job_id;
            self.next_audio_job_id = next_job_id;
            let clips = audio
                .into_iter()
                .enumerate()
                .map(|(index, bytes)| crate::audio::AudioEncodedClip {
                    bytes,
                    source: crate::audio::AudioSourceKind::ServerInline,
                    placeholder_ordinal: index + 1,
                })
                .collect();
            let job = AudioPreprocessJob {
                job_id,
                token_ids: prompt_tokens.clone(),
                max_prefill_tokens: self.context_capacity,
                expected_image_count: media.declared_images,
                images,
                clips,
                policy,
                cancelled: cancelled.clone(),
            };
            match stage.try_submit(job) {
                Ok(()) => {
                    self.pending_audio.insert(
                        job_id,
                        PendingAudioState {
                            response_tx,
                            cancelled,
                            prompt_tokens,
                            params,
                            stop_sequences,
                            max_tokens: options.max_tokens,
                            start,
                        },
                    );
                }
                Err(AudioQueueError::Cancelled { .. }) => {}
                Err(error) => {
                    let _ = response_tx.send(GenerateEvent::Error(format!(
                        "OpenXLA audio preprocessing admission failed: {error}"
                    )));
                }
            }
            return;
        }

        if !images.is_empty() && !audio.is_empty() {
            let _ = response_tx.send(GenerateEvent::Error(
                "mixed image/audio input is not qualified for the loaded OpenXLA bundle"
                    .to_string(),
            ));
            return;
        }
        if images.is_empty() && audio.is_empty() {
            self.submit_text(
                prompt_tokens,
                options.max_tokens,
                params,
                stop_sequences,
                start,
                response_tx,
                cancelled,
            );
            return;
        }
        if !audio.is_empty() {
            self.submit_audio(
                prompt_tokens,
                options.max_tokens,
                params,
                stop_sequences,
                start,
                audio,
                response_tx,
                cancelled,
            );
            return;
        }

        let Some(stage) = self.image_preprocessor.as_ref() else {
            let _ = response_tx.send(GenerateEvent::Error(
                "the loaded OpenXLA model/runtime bundle does not support image input".to_string(),
            ));
            return;
        };
        let Some(next_job_id) = self.next_image_job_id.checked_add(1) else {
            let _ = response_tx.send(GenerateEvent::Error(
                "OpenXLA image preprocessing request id overflowed".to_string(),
            ));
            return;
        };
        let job_id = self.next_image_job_id;
        self.next_image_job_id = next_job_id;
        let job = ImagePreprocessJob {
            job_id,
            token_ids: prompt_tokens.clone(),
            expected_image_count: media.declared_images,
            images,
            cancelled: cancelled.clone(),
        };
        match stage.try_submit(job) {
            Ok(()) => {
                self.pending_images.insert(
                    job_id,
                    PendingImageState {
                        response_tx,
                        cancelled,
                        prompt_tokens,
                        params,
                        stop_sequences,
                        max_tokens: options.max_tokens,
                        start,
                    },
                );
            }
            Err(mpsc::TrySendError::Full(_)) => {
                let _ = response_tx.send(GenerateEvent::Error(
                    "OpenXLA image preprocessing queue is full; retry later".to_string(),
                ));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                let _ = response_tx.send(GenerateEvent::Error(
                    "OpenXLA image preprocessor is unavailable".to_string(),
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_audio(
        &mut self,
        prompt_tokens: Vec<i32>,
        max_tokens: usize,
        params: SampleParams,
        stop_sequences: Vec<String>,
        start: Instant,
        audio: Vec<Vec<u8>>,
        response_tx: mpsc::Sender<GenerateEvent>,
        cancelled: Arc<AtomicBool>,
    ) {
        let (Some(stage), Some(policy)) = (self.audio_preprocessor.as_ref(), self.audio_policy)
        else {
            let _ = response_tx.send(GenerateEvent::Error(
                "the loaded OpenXLA model/runtime bundle does not support audio input".to_string(),
            ));
            return;
        };
        let Some(next_job_id) = self.next_audio_job_id.checked_add(1) else {
            let _ = response_tx.send(GenerateEvent::Error(
                "OpenXLA audio preprocessing request id overflowed".to_string(),
            ));
            return;
        };
        let job_id = self.next_audio_job_id;
        self.next_audio_job_id = next_job_id;
        let clips = audio
            .into_iter()
            .enumerate()
            .map(|(index, bytes)| AudioEncodedClip {
                bytes,
                source: AudioSourceKind::ServerInline,
                placeholder_ordinal: index + 1,
            })
            .collect();
        let job = AudioPreprocessJob {
            job_id,
            token_ids: prompt_tokens.clone(),
            max_prefill_tokens: self.engine.context_capacity(),
            expected_image_count: 0,
            images: Vec::new(),
            clips,
            policy,
            cancelled: cancelled.clone(),
        };
        match stage.try_submit(job) {
            Ok(()) => {
                self.pending_audio.insert(
                    job_id,
                    PendingAudioState {
                        response_tx,
                        cancelled,
                        prompt_tokens,
                        params,
                        stop_sequences,
                        max_tokens,
                        start,
                    },
                );
            }
            Err(AudioQueueError::Cancelled { .. }) => {}
            Err(AudioQueueError::Full) => {
                let _ = response_tx.send(GenerateEvent::Error(
                    "OpenXLA audio preprocessing queue is full; retry later".to_string(),
                ));
            }
            Err(error) => {
                let _ = response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA audio preprocessing admission failed: {error}"
                )));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_text(
        &mut self,
        prompt_tokens: Vec<i32>,
        max_tokens: usize,
        params: SampleParams,
        stop_sequences: Vec<String>,
        start: Instant,
        response_tx: mpsc::Sender<GenerateEvent>,
        cancelled: Arc<AtomicBool>,
    ) {
        let prompt_len = prompt_tokens.len();
        if max_tokens == 0 {
            self.finish_zero_budget(&prompt_tokens, prompt_len, start, response_tx);
            return;
        }
        // `--max-queue-depth`: refuse rather than grow the engine's queue without
        // bound. Checked after the zero-budget shortcut, because that answer needs
        // no engine work and must keep working under load.
        if self.queue_full() {
            Self::reject_queue_full(response_tx);
            return;
        }
        let Some(max_tokens) = self.admitted_max_tokens(prompt_len, max_tokens) else {
            self.reject_no_generation_room(response_tx, prompt_len, max_tokens);
            return;
        };
        match self.engine.submit(&prompt_tokens, max_tokens, params) {
            Ok(req_id) => {
                self.batch_observability.record_prefill_start(prompt_len);
                self.states.insert(
                    req_id,
                    ServeState {
                        response_tx,
                        cancelled,
                        detok: StreamingDecodeState::new(&self.tokenizer, &prompt_tokens),
                        stop: StopMatcher::new(stop_sequences),
                        start,
                        effective_prefill_len: prompt_len,
                        prefill_reported: false,
                        max_tokens,
                        generated_tokens: 0,
                    },
                );
            }
            Err(error) => {
                let _ = response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA submit failed: {error}"
                )));
            }
        }
    }

    /// Answer a `max_tokens = 0` request without generating. `prompt_len` is
    /// the length the request would have been prefilled with: the expanded
    /// prepared length for media, so `usage` matches a budgeted request.
    fn finish_zero_budget(
        &self,
        prompt_tokens: &[i32],
        prompt_len: usize,
        start: Instant,
        response_tx: mpsc::Sender<GenerateEvent>,
    ) {
        let detok = StreamingDecodeState::new(&self.tokenizer, prompt_tokens);
        let _ = response_tx.send(GenerateEvent::Done(detok.finish(start, prompt_len, 0)));
    }

    pub(super) fn handle_preprocessed(&mut self, result: ImagePreprocessResult) {
        let Some(state) = self.pending_images.remove(&result.job_id) else {
            return;
        };
        if state.cancelled.load(Ordering::Acquire) {
            return;
        }
        let prepared = match result.outcome {
            ImagePreprocessOutcome::Prepared(prepared) => prepared,
            ImagePreprocessOutcome::Cancelled => return,
            ImagePreprocessOutcome::Failed(error) => {
                let _ = state.response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA image preprocessing failed: {error}"
                )));
                return;
            }
        };
        let effective_prefill_len = prepared.sequence_len();
        if state.max_tokens == 0 {
            self.finish_zero_budget(
                &state.prompt_tokens,
                effective_prefill_len,
                state.start,
                state.response_tx,
            );
            return;
        }
        // The prepared payload below is a whole static-shape embeddings buffer
        // plus its attention bias, so it is exactly what must not accumulate
        // without bound in the engine queue (`--max-queue-depth`).
        if self.queue_full() {
            Self::reject_queue_full(state.response_tx);
            return;
        }
        let Some(max_tokens) = self.admitted_max_tokens(effective_prefill_len, state.max_tokens)
        else {
            self.reject_no_generation_room(
                state.response_tx,
                effective_prefill_len,
                state.max_tokens,
            );
            return;
        };

        let submitted = match prepared {
            PreparedImagePrefill::Standard(prepared) => {
                self.engine
                    .submit_prepared(prepared, max_tokens, state.params)
            }
            PreparedImagePrefill::DeepStack(request) => {
                self.engine
                    .submit_deepstack_prepared(request, max_tokens, state.params)
            }
        };
        match submitted {
            Ok(req_id) => {
                // Throughput, KV accounting and the reported prompt count all
                // use the expanded prepared length (issue #2420).
                self.batch_observability
                    .record_prefill_start(effective_prefill_len);
                self.states.insert(
                    req_id,
                    ServeState {
                        response_tx: state.response_tx,
                        cancelled: state.cancelled,
                        detok: StreamingDecodeState::new(&self.tokenizer, &state.prompt_tokens),
                        stop: StopMatcher::new(state.stop_sequences),
                        start: state.start,
                        effective_prefill_len,
                        prefill_reported: false,
                        max_tokens,
                        generated_tokens: 0,
                    },
                );
            }
            Err(error) => {
                let _ = state.response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA prepared-prefill admission failed: {error}"
                )));
            }
        }
    }

    fn handle_audio_preprocessed(&mut self, result: AudioPreprocessResult) {
        let Some(state) = self.pending_audio.remove(&result.job_id) else {
            return;
        };
        if state.cancelled.load(Ordering::Acquire) {
            return;
        }
        let prepared = match result.outcome {
            AudioPreprocessOutcome::Prepared(prepared) => prepared,
            AudioPreprocessOutcome::Cancelled(checkpoint) => {
                tracing::debug!(
                    ?checkpoint,
                    "OpenXLA audio preprocessing cancelled before admission"
                );
                return;
            }
            AudioPreprocessOutcome::Failed(error) => {
                let _ = state.response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA audio preprocessing failed: {error}"
                )));
                return;
            }
        };
        let effective_prefill_len = prepared.sequence_len();
        if state.max_tokens == 0 {
            self.finish_zero_budget(
                &state.prompt_tokens,
                effective_prefill_len,
                state.start,
                state.response_tx,
            );
            return;
        }
        if self.queue_full() {
            Self::reject_queue_full(state.response_tx);
            return;
        }
        let Some(max_tokens) = self.admitted_max_tokens(effective_prefill_len, state.max_tokens)
        else {
            self.reject_no_generation_room(
                state.response_tx,
                effective_prefill_len,
                state.max_tokens,
            );
            return;
        };
        let submitted = match prepared {
            AudioPreparedRequest::Generic(prepared) => {
                self.engine
                    .submit_prepared(prepared, max_tokens, state.params)
            }
            AudioPreparedRequest::Gemma3n(prepared) => self.engine.submit_gemma3n_prepared(
                prepared.into_request(),
                max_tokens,
                state.params,
            ),
        };
        match submitted {
            Ok(req_id) => {
                self.batch_observability
                    .record_prefill_start(effective_prefill_len);
                self.states.insert(
                    req_id,
                    ServeState {
                        response_tx: state.response_tx,
                        cancelled: state.cancelled,
                        detok: StreamingDecodeState::new(&self.tokenizer, &state.prompt_tokens),
                        stop: StopMatcher::new(state.stop_sequences),
                        start: state.start,
                        effective_prefill_len,
                        prefill_reported: false,
                        max_tokens,
                        generated_tokens: 0,
                    },
                );
            }
            Err(error) => {
                let _ = state.response_tx.send(GenerateEvent::Error(format!(
                    "OpenXLA audio prepared-prefill admission failed: {error}"
                )));
            }
        }
    }

    pub(super) fn drain_preprocessed(&mut self) {
        self.drain_image_preprocessed();
        self.drain_audio_preprocessed();
    }

    // Clippy proposes rewriting the `match` head as `while let Some(stage) =
    // self.image_preprocessor.as_ref()`, but that head holds a shared borrow of
    // `self` for the whole body, which then calls `&mut self` methods and clears
    // the field. Taking the receiver result inside the loop ends the borrow at
    // the `let`, so the `match` shape is load-bearing rather than stylistic.
    #[allow(clippy::while_let_loop)]
    fn drain_image_preprocessed(&mut self) {
        loop {
            let received = match self.image_preprocessor.as_ref() {
                Some(stage) => stage.try_recv(),
                None => break,
            };
            match received {
                Ok(result) => self.handle_preprocessed(result),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.image_preprocessor = None;
                    for (_, state) in self.pending_images.drain() {
                        let _ = state.response_tx.send(GenerateEvent::Error(
                            "OpenXLA image preprocessor stopped unexpectedly".to_string(),
                        ));
                    }
                    break;
                }
            }
        }
    }

    #[allow(clippy::while_let_loop)]
    fn drain_audio_preprocessed(&mut self) {
        loop {
            let received = match self.audio_preprocessor.as_ref() {
                Some(stage) => stage.try_recv(),
                None => return,
            };
            match received {
                Ok(result) => self.handle_audio_preprocessed(result),
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.audio_preprocessor = None;
                    self.audio_policy = None;
                    for (_, state) in self.pending_audio.drain() {
                        let _ = state.response_tx.send(GenerateEvent::Error(
                            "OpenXLA audio preprocessor stopped unexpectedly".to_string(),
                        ));
                    }
                    return;
                }
            }
        }
    }

    fn handle(&mut self, request: ModelRequest) {
        match request {
            ModelRequest::Generate {
                prompt,
                prompt_token_ids,
                options,
                runtime: _,
                images,
                audio,
                videos,
                media,
                queue_reservation: _,
                response_tx,
                cancelled,
            } => self.admit(
                prompt,
                prompt_token_ids,
                options,
                images,
                audio,
                videos,
                media,
                response_tx,
                cancelled,
            ),
            ModelRequest::PromptCacheWarmup { .. } => {
                // Only the BatchScheduler owns a prompt cache; the XLA worker
                // has no snapshot state to warm, so the job is dropped without
                // touching admission state. Recurrent models never get a store
                // here at all: see `server::xla_prompt_cache_guard` (#3341).
            }
            ModelRequest::Shutdown => {
                self.shutdown = true;
                for state in self.pending_images.values() {
                    state.cancelled.store(true, Ordering::Release);
                }
                self.pending_images.clear();
                for state in self.pending_audio.values() {
                    state.cancelled.store(true, Ordering::Release);
                }
                self.pending_audio.clear();
            }
        }
    }

    /// Block on the request channel only when no image result is outstanding.
    /// With preprocessing in flight, a short timeout keeps the scheduler asleep
    /// without delaying completion or active decode rows.
    pub(super) fn drain_incoming(&mut self, block: bool) {
        if block {
            let request = if self.pending_images.is_empty() && self.pending_audio.is_empty() {
                match self.request_rx.recv() {
                    Ok(request) => request,
                    Err(_) => {
                        self.shutdown = true;
                        return;
                    }
                }
            } else {
                match self.request_rx.recv_timeout(Duration::from_millis(2)) {
                    Ok(request) => request,
                    Err(mpsc::RecvTimeoutError::Timeout) => return,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        self.shutdown = true;
                        return;
                    }
                }
            };
            self.handle(request);
        }
        loop {
            match self.request_rx.try_recv() {
                Ok(request) => self.handle(request),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.shutdown = true;
                    break;
                }
            }
        }
    }
}

#[cfg(feature = "xla-diagnostics")]
fn validate_reference_prompt_tokens_from_env(prompt_tokens: &[i32]) -> Result<(), String> {
    const ENV_NAME: &str = "MLXCEL_XLA_REFERENCE_EXPECT_UNEXPANDED_IDS";
    let Ok(raw) = std::env::var(ENV_NAME) else {
        return Ok(());
    };
    let expected: Vec<i32> = serde_json::from_str(&raw)
        .map_err(|error| format!("{ENV_NAME} must be a JSON integer array: {error}"))?;
    if prompt_tokens != expected {
        return Err(format!(
            "OpenXLA reference prompt mismatch before admission: expected {expected:?}, \
             server rendered {prompt_tokens:?}"
        ));
    }
    tracing::info!(
        unexpanded_prompt_ids = ?prompt_tokens,
        "OpenXLA reference prompt matched before admission"
    );
    Ok(())
}

fn sample_params(options: &ServerGenerateOptions) -> SampleParams {
    let sampling = &options.sampling;
    SampleParams {
        temperature: sampling.temperature,
        top_k: sampling.top_k.max(0) as usize,
        top_p: sampling.top_p,
        min_p: sampling.min_p,
        seed: sampling.seed,
        repetition_penalty: sampling.repetition_penalty,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        dry_multiplier: sampling.dry_multiplier,
        dry_base: sampling.dry_base,
        dry_allowed_length: sampling.dry_allowed_length,
        dry_penalty_last_n: sampling.dry_penalty_last_n,
        dry_sequence_breakers: sampling.dry_sequence_breakers.clone(),
        penalty_last_n: sampling.penalty_last_n,
    }
}
