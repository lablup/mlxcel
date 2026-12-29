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

/// The one token [`ModelProvider::media_expanding_for_route_tests`] generates.
pub(crate) const MEDIA_EXPANDING_TOKEN: &str = "ok";

/// One request the media-expanding route-test provider received (issue #3904).
pub(crate) struct RouteRequestLog {
    pub(crate) prompt: String,
    pub(crate) count_only: bool,
    /// The window of the expanded-prompt check the request carried.
    pub(crate) check_context: Option<usize>,
}

impl ModelProvider {
    /// Build a model-free provider that records the options dispatched by HTTP
    /// route tests and immediately returns an empty successful generation.
    pub(crate) fn recording_for_route_tests(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
    ) -> Self {
        Self::recording_for_route_tests_with_admission(options_tx, false, usize::MAX)
    }

    pub(crate) fn recording_for_route_tests_with_admission(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        single_stream_admission: bool,
        max_queue_depth: usize,
    ) -> Self {
        Self::recording_for_route_tests_inner(
            options_tx,
            single_stream_admission,
            max_queue_depth,
            None,
            None,
            0,
            None,
        )
    }

    /// The same provider, answering as a request a drafter served (issue
    /// #1314), so a route test can assert the `draft_*` keys the response
    /// `timings` block carries for a speculative request.
    pub(crate) fn recording_for_route_tests_with_speculative(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        speculative: SpeculativeStats,
    ) -> Self {
        Self::recording_for_route_tests_inner(
            options_tx,
            false,
            usize::MAX,
            Some(speculative),
            None,
            0,
            None,
        )
    }

    pub(crate) fn memory_admission_for_route_tests(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
    ) -> Self {
        Self::recording_for_route_tests_inner(
            options_tx,
            true,
            1,
            None,
            Some(crate::execution::request_memory::RequestMemoryRejection {
                estimated_bytes: 2048,
                budget_bytes: 1024,
            }),
            0,
            None,
        )
    }

    /// The recording provider, answering every request as if the worker
    /// expanded each media item into `tokens_per_media` soft tokens (issue
    /// #1788): `prompt_tokens` is the rendered prompt's byte length plus that
    /// expansion, for a generation and a count-only request alike.
    ///
    /// A route test can then hold a counting route to the `usage` its
    /// generating sibling reports for the same body, and tell a count taken
    /// through the worker from one taken by encoding the placeholder text.
    pub(crate) fn media_expanding_for_route_tests(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        tokens_per_media: usize,
    ) -> Self {
        Self::recording_for_route_tests_inner(
            options_tx,
            false,
            usize::MAX,
            None,
            None,
            tokens_per_media,
            None,
        )
    }

    /// [`Self::media_expanding_for_route_tests`], also logging every request
    /// to `count_prompts_tx`, so a route test can tell which prompts it
    /// counted on the worker and which generations carried the expanded
    /// check (issue #3904).
    pub(crate) fn media_expanding_for_route_tests_with_count_prompts(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        tokens_per_media: usize,
        count_prompts_tx: mpsc::Sender<RouteRequestLog>,
    ) -> Self {
        Self::recording_for_route_tests_inner(
            options_tx,
            false,
            usize::MAX,
            None,
            None,
            tokens_per_media,
            Some(count_prompts_tx),
        )
    }

    fn recording_for_route_tests_inner(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        single_stream_admission: bool,
        max_queue_depth: usize,
        speculative: Option<SpeculativeStats>,
        memory_rejection: Option<crate::execution::request_memory::RequestMemoryRejection>,
        tokens_per_media: usize,
        count_prompts_tx: Option<mpsc::Sender<RouteRequestLog>>,
    ) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let loaded = Arc::new(AtomicBool::new(true));
        let batch_metrics = Arc::new(BatchMetrics::new());
        if tokens_per_media > 0 {
            batch_metrics.publish_prompt_admission_bound(None);
        }
        let batch_observability = Arc::new(BatchObservability::new());
        let worker_handle = thread::spawn(move || {
            while let Ok(request) = request_rx.recv() {
                match request {
                    ModelRequest::Generate {
                        prompt,
                        mut options,
                        images,
                        audio,
                        videos,
                        queue_reservation,
                        response_tx,
                        ..
                    } => {
                        drop(queue_reservation);
                        if let Some(count_prompts_tx) = &count_prompts_tx {
                            let check_context = options
                                .admission_notification
                                .as_ref()
                                .and_then(|notification| notification.expanded_context());
                            let _ = count_prompts_tx.send(RouteRequestLog {
                                prompt: prompt.clone(),
                                count_only: options.count_prompt_only,
                                check_context,
                            });
                        }
                        let prompt_tokens = if tokens_per_media == 0 {
                            0
                        } else {
                            prompt.len()
                                + tokens_per_media * (images.len() + audio.len() + videos.len())
                        };
                        if let Some(mut check) =
                            AdmissionNotification::take_expanded_check(&mut options)
                            && !check.check(prompt_tokens)
                        {
                            let _ = options_tx.send(options);
                            let _ = response_tx
                                .send(GenerateEvent::Error(check.message(prompt_tokens)));
                            continue;
                        }
                        if let Some(rejection) = memory_rejection {
                            if options.max_tokens >= 64 {
                                let _ = options_tx.send(options);
                                let _ = response_tx
                                    .send(GenerateEvent::RequestMemoryRejected(rejection));
                                continue;
                            }
                            let _ = response_tx.send(GenerateEvent::Admitted);
                        }
                        // A request carrying string stop sequences is answered
                        // as a generation that one of them ended (issue #1466),
                        // so route tests can assert the b10621
                        // `stop_type` / `stopping_word` mapping without a model.
                        // A request without `stop` keeps the empty canned
                        // generation every other route test depends on.
                        let stop_kind = options
                            .stop_sequences
                            .as_deref()
                            .and_then(<[String]>::first)
                            .map(|word| crate::server::model_provider::StopKind::Word(word.clone()))
                            .unwrap_or(crate::server::model_provider::StopKind::Eos);
                        // The media-expanding provider generates the way the
                        // batch scheduler does (issue #2337): the prefill
                        // report with the expanded length comes first, then
                        // one token. A count-only request stops before
                        // prefill, so it reports neither.
                        let generates = tokens_per_media > 0 && !options.count_prompt_only;
                        let _ = options_tx.send(options);
                        if generates {
                            let _ = response_tx.send(GenerateEvent::Prefill(PrefillStats {
                                prompt_tokens,
                                cached_tokens: 0,
                                prompt_ms: 0,
                                processed: prompt_tokens,
                                first_token: true,
                            }));
                            let _ = response_tx.send(GenerateEvent::Token(
                                MEDIA_EXPANDING_TOKEN.to_string(),
                                TokenMeta::default(),
                            ));
                        }
                        let _ = response_tx.send(GenerateEvent::Done(GenerationResult {
                            text: if generates {
                                MEDIA_EXPANDING_TOKEN.to_string()
                            } else {
                                String::new()
                            },
                            prompt_tokens,
                            completion_tokens: usize::from(generates),
                            generation_time_ms: 0,
                            prompt_eval_ms: 0,
                            generation_only_ms: 0,
                            decode_window_tokens: Some(0),
                            finish_reason: "stop".to_string(),
                            ran_to_end: true,
                            stop_kind,
                            logprobs: None,
                            cached_tokens: 0,
                            // A canned id run so a route test can assert the
                            // `return_tokens` projection (#1477); the counts
                            // stay zero, as every other route test expects.
                            generated_token_ids: vec![9001, 9002],
                            structured_output: None,
                            speculative,
                        }));
                    }
                    ModelRequest::PromptCacheWarmup { .. } => continue,
                    ModelRequest::Shutdown => break,
                }
            }
        });
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);

        Self {
            request_tx,
            model_id: "route-test-model".to_string(),
            created_at: 0,
            loaded,
            snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
            paged_sliding_capable: Arc::new(AtomicBool::new(false)),
            chat_unavailable: Arc::new(AtomicBool::new(false)),
            batch_metrics,
            batch_observability,
            max_queue_depth,
            request_memory_admission: memory_rejection.is_some(),
            single_stream_queue_admission: Arc::new(AtomicBool::new(single_stream_admission)),
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            wait_for_watcher_on_drop: true,
        }
    }

    /// Tokenize on the dispatch thread, as a served model's provider does, so
    /// a route test can exercise the pre-header prompt refusal (#2877).
    pub(crate) fn with_prompt_tokenizer_for_route_tests(
        mut self,
        tokenizer: crate::tokenizer::MlxcelTokenizer,
    ) -> Self {
        self.prompt_tokenizer = Some(Arc::new(tokenizer));
        self
    }

    pub(crate) fn chat_unavailable_for_route_tests() -> Self {
        Self::closed_worker_for_route_tests(true, false)
    }

    pub(crate) fn exited_chat_worker_for_route_tests() -> Self {
        Self::closed_worker_for_route_tests(false, true)
    }

    /// A chat worker that has neither loaded nor reached a terminal state yet.
    pub(crate) fn loading_chat_worker_for_route_tests() -> Self {
        Self::closed_worker_for_route_tests(false, false)
    }

    fn closed_worker_for_route_tests(chat_unavailable: bool, loaded: bool) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        drop(request_rx);
        let batch_metrics = Arc::new(BatchMetrics::new());
        let (worker_handle, worker_exit) = observe_worker_exit(thread::spawn(|| {}));
        Self {
            request_tx,
            model_id: "route-test-model".to_string(),
            created_at: 0,
            loaded: Arc::new(AtomicBool::new(loaded)),
            snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
            paged_sliding_capable: Arc::new(AtomicBool::new(false)),
            chat_unavailable: Arc::new(AtomicBool::new(chat_unavailable)),
            batch_metrics,
            batch_observability: Arc::new(BatchObservability::new()),
            max_queue_depth: usize::MAX,
            request_memory_admission: false,
            single_stream_queue_admission: Arc::new(AtomicBool::new(false)),
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            wait_for_watcher_on_drop: true,
        }
    }

    /// Build a model-free provider whose worker sleeps for `delay` before it
    /// reads its request channel (#2745).
    ///
    /// A real model load has no cancellation point, so the process exit path
    /// must handle a worker that has not reached its request loop yet. This
    /// fake reproduces that window: a shutdown sent before the sleep ends is
    /// queued but not observed until it does.
    pub(crate) fn slow_to_start_worker_for_tests(delay: std::time::Duration) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let worker_handle = thread::spawn(move || {
            thread::sleep(delay);
            while let Ok(request) = request_rx.recv() {
                if matches!(request, ModelRequest::Shutdown) {
                    break;
                }
            }
        });
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);
        Self {
            request_tx,
            model_id: "slow-start-test-model".to_string(),
            created_at: 0,
            loaded: Arc::new(AtomicBool::new(true)),
            snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
            paged_sliding_capable: Arc::new(AtomicBool::new(false)),
            chat_unavailable: Arc::new(AtomicBool::new(false)),
            batch_metrics: Arc::new(BatchMetrics::new()),
            batch_observability: Arc::new(BatchObservability::new()),
            max_queue_depth: usize::MAX,
            request_memory_admission: false,
            single_stream_queue_admission: Arc::new(AtomicBool::new(false)),
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            wait_for_watcher_on_drop: false,
        }
    }

    /// Build a model-free provider whose streaming output is driven step by
    /// step from the test (#1444). Each `ModelRequest::Generate` consumes
    /// [`ScriptedStreamStep`]s from the returned handle until a `Finish`,
    /// then answers `GenerateEvent::Done`. The worker checks the request's
    /// cancellation token before every step, so a test can assert that
    /// `DELETE /v1/stream` (or a plain disconnect) aborts the generation.
    ///
    /// After cancellation the worker still consumes steps until the `Finish`
    /// that closes the scripted request, so a test must always send one.
    pub(crate) fn scripted_streaming_for_route_tests(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
    ) -> (Self, ScriptedStreamHandle) {
        Self::scripted_streaming_for_route_tests_inner(options_tx, None, None, None)
    }

    /// The same scripted provider, also forwarding each dispatched rendered
    /// prompt, so a route test can assert what the chat template produced
    /// (issue #2110).
    pub(crate) fn scripted_streaming_for_route_tests_with_prompts(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        prompt_tx: mpsc::Sender<String>,
    ) -> (Self, ScriptedStreamHandle) {
        Self::scripted_streaming_for_route_tests_inner(options_tx, None, Some(prompt_tx), None)
    }

    /// The same scripted provider, answering as a request a drafter served
    /// (issue #1314), so a streaming route test can drive real content frames
    /// and still assert which frame carries the acceptance block.
    pub(crate) fn scripted_streaming_for_route_tests_with_speculative(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        speculative: SpeculativeStats,
    ) -> (Self, ScriptedStreamHandle) {
        Self::scripted_streaming_for_route_tests_inner(options_tx, Some(speculative), None, None)
    }

    pub(crate) fn scripted_streaming_for_admission_tests(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        prompt_tx: mpsc::Sender<String>,
        admission: ScriptedAdmission,
    ) -> (Self, ScriptedStreamHandle) {
        Self::scripted_streaming_for_route_tests_inner(
            options_tx,
            None,
            Some(prompt_tx),
            Some(admission),
        )
    }

    fn scripted_streaming_for_route_tests_inner(
        options_tx: mpsc::Sender<ServerGenerateOptions>,
        speculative: Option<SpeculativeStats>,
        prompt_tx: Option<mpsc::Sender<String>>,
        admission: Option<ScriptedAdmission>,
    ) -> (Self, ScriptedStreamHandle) {
        let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
        let (step_tx, step_rx) = mpsc::channel::<ScriptedStreamStep>();
        let cancellation_flags: Arc<std::sync::Mutex<Vec<Arc<AtomicBool>>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let flags_for_worker = cancellation_flags.clone();
        let answered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let answered_by_worker = answered.clone();
        let loaded = Arc::new(AtomicBool::new(true));
        let batch_metrics = Arc::new(BatchMetrics::new());
        if matches!(admission, Some(ScriptedAdmission::Expanded(_))) {
            batch_metrics.publish_prompt_admission_bound(None);
        }
        let batch_observability = Arc::new(BatchObservability::new());
        let worker_handle = thread::spawn(move || {
            while let Ok(request) = request_rx.recv() {
                match request {
                    ModelRequest::Generate {
                        prompt,
                        mut options,
                        queue_reservation,
                        response_tx,
                        cancelled,
                        ..
                    } => {
                        drop(queue_reservation);
                        if let Some(prompt_tx) = prompt_tx.as_ref() {
                            let _ = prompt_tx.send(prompt);
                        }
                        let overflow = if let Some(ScriptedAdmission::Expanded(tokens)) = admission
                            && let Some(mut check) =
                                AdmissionNotification::take_expanded_check(&mut options)
                            && !check.check(tokens)
                        {
                            Some(check.message(tokens))
                        } else {
                            None
                        };
                        let _ = options_tx.send(options);
                        if let Ok(mut flags) = flags_for_worker.lock() {
                            flags.push(cancelled.clone());
                        }
                        if let Some(error) = overflow {
                            let _ = response_tx.send(GenerateEvent::Error(error));
                            continue;
                        }
                        let mut text = String::new();
                        let mut tokens_emitted = 0usize;
                        let mut token_ids = Vec::new();
                        let mut aborted = false;
                        let mut finish_reason = "stop";
                        let mut stop_kind = crate::server::model_provider::StopKind::Eos;
                        let mut failure = None;
                        let slot = crate::server::model_provider::PreviewSlot::default();
                        while let Ok(step) = step_rx.recv() {
                            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                                aborted = true;
                            }
                            match step {
                                ScriptedStreamStep::Admit => {
                                    let _ = response_tx.send(GenerateEvent::Admitted);
                                }
                                ScriptedStreamStep::Token(token, token_id) => {
                                    if aborted {
                                        continue;
                                    }
                                    text.push_str(&token);
                                    tokens_emitted += 1;
                                    token_ids.extend(token_id);
                                    let meta = TokenMeta {
                                        token_id,
                                        ..TokenMeta::default()
                                    };
                                    let _ = response_tx.send(GenerateEvent::Token(token, meta));
                                }
                                ScriptedStreamStep::Snapshot(preview) => {
                                    let meta = TokenMeta {
                                        diffusion_snapshot: true,
                                        ..Default::default()
                                    };
                                    let _ = response_tx.send(GenerateEvent::Token(preview, meta));
                                }
                                ScriptedStreamStep::Preview(preview) => {
                                    slot.offer(preview, &response_tx);
                                }
                                ScriptedStreamStep::Commit(committed) => {
                                    token_ids.clear();
                                    text = committed;
                                    tokens_emitted = 1;
                                    break;
                                }
                                ScriptedStreamStep::Fail(message) => {
                                    failure = Some(message);
                                    break;
                                }
                                ScriptedStreamStep::Finish => break,
                                ScriptedStreamStep::FinishLength => {
                                    finish_reason = "length";
                                    break;
                                }
                                ScriptedStreamStep::FinishWith {
                                    finish_reason: reason,
                                    stop_kind: kind,
                                } => {
                                    finish_reason = reason;
                                    stop_kind = kind;
                                    break;
                                }
                            }
                        }
                        if let Some(message) = failure {
                            let _ = response_tx.send(GenerateEvent::Error(message));
                            continue;
                        }
                        let _ = response_tx.send(GenerateEvent::Done(GenerationResult {
                            text,
                            prompt_tokens: 1,
                            completion_tokens: tokens_emitted,
                            generation_time_ms: 1,
                            prompt_eval_ms: 0,
                            generation_only_ms: 1,
                            decode_window_tokens: Some(tokens_emitted.saturating_sub(1)),
                            finish_reason: finish_reason.to_string(),
                            ran_to_end: !aborted,
                            stop_kind,
                            logprobs: None,
                            cached_tokens: 0,
                            generated_token_ids: match token_ids.len() {
                                // Preserve the legacy text-only return_tokens fixture (#1477).
                                0 => vec![9001, 9002],
                                len if len == tokens_emitted => token_ids,
                                // A partial id sequence cannot describe the completed text.
                                _ => Vec::new(),
                            },
                            structured_output: None,
                            speculative,
                        }));
                        answered_by_worker.fetch_add(1, std::sync::atomic::Ordering::Release);
                    }
                    ModelRequest::PromptCacheWarmup { .. } => continue,
                    ModelRequest::Shutdown => break,
                }
            }
        });
        let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);
        let provider = Self {
            request_tx,
            model_id: "route-test-model".to_string(),
            created_at: 0,
            loaded,
            snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
            paged_sliding_capable: Arc::new(AtomicBool::new(false)),
            chat_unavailable: Arc::new(AtomicBool::new(false)),
            batch_metrics,
            batch_observability,
            max_queue_depth: usize::MAX,
            request_memory_admission: matches!(admission, Some(ScriptedAdmission::Memory)),
            single_stream_queue_admission: Arc::new(AtomicBool::new(false)),
            sleeping: Arc::new(AtomicBool::new(false)),
            prompt_cache: None,
            prompt_tokenizer: None,
            decode_hang_timeout: DECODE_HANG_TIMEOUT,
            worker_exit,
            _worker_handle: worker_handle,
            wait_for_watcher_on_drop: true,
        };
        (
            provider,
            ScriptedStreamHandle {
                step_tx,
                cancellation_flags,
                answered,
            },
        )
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ScriptedAdmission {
    Expanded(usize),
    Memory,
}

/// One step of a scripted streaming generation (#1444).
pub(crate) enum ScriptedStreamStep {
    Admit,
    /// Emit one token to the live stream.
    Token(String, Option<i32>),
    /// Replace a preview without contributing any committed tokens.
    Snapshot(String),
    /// Offer a preview as the diffusion workers do: it replaces one that the
    /// route has not taken yet.
    Preview(String),
    /// End a snapshot stream with committed text carried only by Done.
    Commit(String),
    /// End the current request with a successful `Done`.
    Finish,
    /// End it as a generation that hit its output limit (`length`).
    FinishLength,
    /// End it with an explicit finish reason and stop kind, as the scheduler
    /// reports a matched stop string or an exhausted context window.
    FinishWith {
        finish_reason: &'static str,
        stop_kind: crate::server::model_provider::StopKind,
    },
    /// End it as a failed generation (`GenerateEvent::Error`), as a scheduler
    /// does alongside `FinishReason::Error` (#2877).
    Fail(String),
}

/// Test-side driver for [`ModelProvider::scripted_streaming_for_route_tests`].
pub(crate) struct ScriptedStreamHandle {
    step_tx: mpsc::Sender<ScriptedStreamStep>,
    /// One entry per dispatched `Generate`, in dispatch order: the request's
    /// scheduler cancellation token, so tests can assert whether a disconnect
    /// or a `DELETE /v1/stream` aborted the generation.
    cancellation_flags: Arc<std::sync::Mutex<Vec<Arc<AtomicBool>>>>,
    /// Generations the worker has ended with a result.
    answered: Arc<std::sync::atomic::AtomicUsize>,
}

impl ScriptedStreamHandle {
    pub(crate) fn admit(&self) {
        let _ = self.step_tx.send(ScriptedStreamStep::Admit);
    }

    pub(crate) fn token(&self, token: &str) {
        let _ = self
            .step_tx
            .send(ScriptedStreamStep::Token(token.to_string(), None));
    }

    /// Emit the decoded piece and retain its id in the completed result.
    pub(crate) fn token_with_id(&self, token: String, id: i32) {
        self.step_tx
            .send(ScriptedStreamStep::Token(token, Some(id)))
            .expect("scripted worker accepts the token");
    }

    pub(crate) fn snapshot(&self, text: &str) {
        let _ = self
            .step_tx
            .send(ScriptedStreamStep::Snapshot(text.to_owned()));
    }

    pub(crate) fn preview(&self, text: &str) {
        let _ = self
            .step_tx
            .send(ScriptedStreamStep::Preview(text.to_owned()));
    }

    pub(crate) fn commit(&self, text: &str) {
        let _ = self
            .step_tx
            .send(ScriptedStreamStep::Commit(text.to_owned()));
    }

    pub(crate) fn finish(&self) {
        let _ = self.step_tx.send(ScriptedStreamStep::Finish);
    }

    /// End the current request with a generation error.
    pub(crate) fn fail(&self, message: &str) {
        let _ = self
            .step_tx
            .send(ScriptedStreamStep::Fail(message.to_string()));
    }

    /// End the current request with `finish_reason: "length"`.
    pub(crate) fn finish_length(&self) {
        let _ = self.step_tx.send(ScriptedStreamStep::FinishLength);
    }

    /// End the current request with an explicit finish reason and stop kind.
    pub(crate) fn finish_with(
        &self,
        finish_reason: &'static str,
        stop_kind: crate::server::model_provider::StopKind,
    ) {
        let _ = self.step_tx.send(ScriptedStreamStep::FinishWith {
            finish_reason,
            stop_kind,
        });
    }

    /// Generations the worker has ended with a result, whether or not the
    /// route has received it yet.
    pub(crate) fn answered(&self) -> usize {
        self.answered.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The cancellation token of the `index`-th dispatched generation.
    pub(crate) fn cancellation_flag(&self, index: usize) -> Option<Arc<AtomicBool>> {
        self.cancellation_flags.lock().ok()?.get(index).cloned()
    }
}
