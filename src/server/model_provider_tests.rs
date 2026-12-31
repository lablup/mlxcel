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

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::sampling::{LogprobsConfig, TokenLogprobData};

use super::{
    AdmissionWaiter, ChatWorkerGoneError, DECODE_HANG_TIMEOUT, GenerateEvent, GenerationResult,
    ModelProvider, ModelRequest, PrefillStats, PreviewSlot, QueueReservationMode,
    RequestRuntimeDefaults, SingleStreamQueueReservation, StopKind, TokenMeta,
    await_request_admission, drain_generation_events, drain_generation_events_with_logprobs,
    drain_generation_events_with_logprobs_observing_prefill, drain_generation_events_with_prefill,
    legacy_request_memory_admission_enabled, observe_worker_exit,
    request_memory_provider_wait_enabled, request_memory_worker_path_supported,
    send_shutdown_signal, tokenize_prompt_for_generation,
    tokenize_prompt_for_generation_with_ordered_media, validated_decode_hang_timeout,
};
use crate::server::batch::BatchObservability;
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

fn sample_result() -> GenerationResult {
    GenerationResult {
        generated_token_ids: Vec::new(),
        text: "hello".to_string(),
        prompt_tokens: 3,
        completion_tokens: 2,
        generation_time_ms: 10,
        prompt_eval_ms: 4,
        generation_only_ms: 6,
        decode_window_tokens: Some(1),
        finish_reason: "stop".to_string(),
        ran_to_end: true,
        stop_kind: StopKind::Eos,
        logprobs: None,
        cached_tokens: 0,
        structured_output: None,
        speculative: None,
    }
}

fn sample_options() -> crate::server::ServerGenerateOptions {
    crate::server::ServerGenerateOptions {
        diffusion: Default::default(),
        n_indent: 0,
        t_max_predict_ms: None,
        reasoning_budget_message: None,
        retention: Default::default(),
        dry_breaker_strings: None,
        logit_bias: Vec::new(),
        logit_bias_texts: Vec::new(),
        post_sampling_probs: false,
        max_tokens: 1,
        sampling: SamplingConfig::default(),
        stop_sequences: None,
        ignore_eos: false,
        priority: crate::server::batch::RequestPriority::default(),
        lora_scales: None,
        logprobs: LogprobsConfig {
            enabled: false,
            top_k: 0,
            source: Default::default(),
        },
        reasoning_budget: crate::server::config::ReasoningBudgetOverride::default(),
        thinking_enter_block_on_start: false,
        thinking_primed_close: None,
        reasoning_control: None,
        prompt_cache_ctx: None,
        structured: None,
        grammar: None,
        image_soft_tokens: None,
        cache_salt_seed: None,
        video_num_frames: None,
        video_min_frames: None,
        pre_rendered_prompt_tokens: None,
        admission_notification: None,
        count_prompt_only: false,
        model_reasoning_effort: None,
    }
}

#[test]
fn drain_generation_events_forwards_tokens_before_done() {
    let (tx, rx) = mpsc::channel();
    tx.send(GenerateEvent::Token("A".to_string(), TokenMeta::default()))
        .unwrap();
    tx.send(GenerateEvent::Token("B".to_string(), TokenMeta::default()))
        .unwrap();
    tx.send(GenerateEvent::Done(sample_result())).unwrap();

    let mut streamed = Vec::new();
    let result =
        drain_generation_events(rx, DECODE_HANG_TIMEOUT, |token| streamed.push(token)).unwrap();

    assert_eq!(streamed, vec!["A".to_string(), "B".to_string()]);
    assert_eq!(result.text, "hello");
    assert_eq!(result.finish_reason, "stop");
}

#[test]
fn drain_generation_events_returns_worker_error() {
    let (tx, rx) = mpsc::channel();
    tx.send(GenerateEvent::Error("boom".to_string())).unwrap();

    let err = drain_generation_events(rx, DECODE_HANG_TIMEOUT, |_| {}).unwrap_err();
    assert!(err.to_string().contains("boom"));
}

#[test]
fn drain_generation_events_reports_closed_channel() {
    let (tx, rx) = mpsc::channel::<GenerateEvent>();
    drop(tx);
    let err = drain_generation_events(rx, DECODE_HANG_TIMEOUT, |_| {}).unwrap_err();
    assert!(err.downcast_ref::<ChatWorkerGoneError>().is_some());
}

#[test]
fn logprobs_drain_forwards_a_held_back_partial_utf8_token() {
    // Issue #3801: the detokenizer withholds a token whose bytes do not complete
    // a UTF-8 character and hands the output thread `None` as its text. The
    // token was still sampled, so its logprobs must reach the streaming
    // callback on an empty-text entry; dropping them makes `logprobs.tokens`
    // shorter than `usage.completion_tokens` for CJK/emoji output.
    let (tx, rx) = mpsc::channel();
    let leading = TokenLogprobData {
        token_id: 235,
        logprob: -0.25,
        top_alternatives: vec![(236, -2.0)],
    };
    let completing = TokenLogprobData {
        token_id: 4711,
        logprob: -0.75,
        top_alternatives: Vec::new(),
    };
    // Two sampled tokens: the first is held back (empty text), the second
    // supplies the character that completes it.
    tx.send(GenerateEvent::TokenWithLogprobs(
        String::new(),
        TokenMeta::default(),
        leading,
    ))
    .unwrap();
    tx.send(GenerateEvent::TokenWithLogprobs(
        "\u{d55c}".to_string(),
        TokenMeta::default(),
        completing,
    ))
    .unwrap();
    tx.send(GenerateEvent::Done(sample_result())).unwrap();

    let mut pieces: Vec<String> = Vec::new();
    let mut ids: Vec<i32> = Vec::new();
    drain_generation_events_with_logprobs(rx, DECODE_HANG_TIMEOUT, |token, lp| {
        pieces.push(token);
        if let Some(lp) = lp {
            ids.push(lp.token_id);
        }
    })
    .unwrap();

    assert_eq!(pieces, vec![String::new(), "\u{d55c}".to_string()]);
    assert_eq!(ids, vec![235, 4711], "one logprob entry per sampled token");
}

#[test]
fn accumulated_logprobs_keep_a_held_back_partial_utf8_token() {
    // The non-streaming routes read `result.logprobs`, which
    // `drain_generation_events` accumulates. A held-back token must still be
    // one entry there (#3801), or `build_completion_logprobs` yields arrays
    // shorter than `usage.completion_tokens`.
    let (tx, rx) = mpsc::channel();
    for (text, token_id) in [("", 235), ("\u{d55c}", 4711)] {
        tx.send(GenerateEvent::TokenWithLogprobs(
            text.to_string(),
            TokenMeta::default(),
            TokenLogprobData {
                token_id,
                logprob: -0.5,
                top_alternatives: Vec::new(),
            },
        ))
        .unwrap();
    }
    tx.send(GenerateEvent::Done(sample_result())).unwrap();

    let mut streamed = Vec::new();
    let result =
        drain_generation_events(rx, DECODE_HANG_TIMEOUT, |token| streamed.push(token)).unwrap();

    // The held-back token contributes no text, and the text-only callback is
    // what the non-streaming route ignores for logprobs.
    assert_eq!(streamed, vec!["\u{d55c}".to_string()]);
    let ids: Vec<i32> = result
        .logprobs
        .expect("logprobs should be Some")
        .iter()
        .map(|lp| lp.token_id)
        .collect();
    assert_eq!(ids, vec![235, 4711], "one logprob entry per sampled token");
}

#[test]
fn drain_generation_events_accumulates_logprobs_from_token_with_logprobs() {
    let (tx, rx) = mpsc::channel();
    let lp = TokenLogprobData {
        token_id: 42,
        logprob: -0.5,
        top_alternatives: vec![(7, -1.2)],
    };
    tx.send(GenerateEvent::TokenWithLogprobs(
        "Hi".to_string(),
        TokenMeta::default(),
        lp,
    ))
    .unwrap();
    tx.send(GenerateEvent::Done(sample_result())).unwrap();

    let mut streamed = Vec::new();
    let result =
        drain_generation_events(rx, DECODE_HANG_TIMEOUT, |token| streamed.push(token)).unwrap();

    assert_eq!(streamed, vec!["Hi".to_string()]);
    let lp_data = result.logprobs.expect("logprobs should be Some");
    assert_eq!(lp_data.len(), 1);
    assert_eq!(lp_data[0].token_id, 42);
    assert!((lp_data[0].logprob - (-0.5)).abs() < 1e-6);
}

#[test]
fn logprobs_drain_forwards_every_prefill_observation() {
    let (tx, rx) = mpsc::channel();
    tx.send(GenerateEvent::Prefill(PrefillStats {
        prompt_tokens: 10,
        cached_tokens: 3,
        processed: 3,
        prompt_ms: 1,
        first_token: false,
    }))
    .unwrap();
    tx.send(GenerateEvent::Prefill(PrefillStats {
        prompt_tokens: 10,
        cached_tokens: 3,
        processed: 8,
        prompt_ms: 2,
        first_token: false,
    }))
    .unwrap();
    tx.send(GenerateEvent::Token("A".to_string(), TokenMeta::default()))
        .unwrap();
    tx.send(GenerateEvent::Done(sample_result())).unwrap();

    let mut observed = Vec::new();
    let mut streamed = Vec::new();
    let result = drain_generation_events_with_logprobs_observing_prefill(
        rx,
        DECODE_HANG_TIMEOUT,
        |token, _| streamed.push(token),
        |stats| observed.push((stats.prompt_tokens, stats.cached_tokens, stats.processed)),
    )
    .unwrap();

    assert_eq!(streamed, vec!["A".to_string()]);
    assert_eq!(result.text, "hello");
    assert_eq!(observed, vec![(10, 3, 3), (10, 3, 8)]);
}

#[test]
fn send_shutdown_signal_enqueues_shutdown_request() {
    let (tx, rx) = mpsc::channel();
    assert!(send_shutdown_signal(&tx));
    assert!(matches!(rx.recv().unwrap(), ModelRequest::Shutdown));
}

#[test]
fn send_shutdown_signal_reports_closed_channel() {
    let (tx, rx) = mpsc::channel::<ModelRequest>();
    drop(rx);
    assert!(!send_shutdown_signal(&tx));
}

#[test]
fn model_provider_relies_on_auto_traits_for_shared_state() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ModelProvider>();
}

#[test]
fn generate_with_live_enqueues_the_captured_runtime_defaults() {
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let worker_handle = std::thread::spawn(move || {
        let ModelRequest::Generate {
            runtime: Some(runtime),
            response_tx,
            ..
        } = request_rx.recv().expect("request")
        else {
            panic!("HTTP live generation must carry runtime defaults");
        };
        assert_eq!(runtime.decode_timeout, Duration::from_secs(17));
        assert_eq!(runtime.diffusion.max_denoising_steps, Some(29));
        assert_eq!(runtime.diffusion.diffusing_interval, 3);
        assert_eq!(runtime.diffusion.confidence_threshold, 0.42);
        assert_eq!(
            runtime.diffusion.sampler,
            crate::server::diffusion_worker::parse_diffusion_sampler("confidence-threshold")
                .expect("valid sampler")
        );
        response_tx
            .send(GenerateEvent::Done(sample_result()))
            .expect("response receiver");
    });
    let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);
    let provider = ModelProvider {
        request_tx,
        model_id: "test-model".to_string(),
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
    };
    let mut live = crate::server::ServerConfig::default().live_settings();
    live.timeout_seconds = 17;
    live.max_denoising_steps = Some(29);
    live.diffusing_interval = 3;
    live.diffusion_sampler = "confidence-threshold".to_string();
    live.diffusion_threshold = Some(0.42);

    let result = provider
        .generate_with_live("hello".to_string(), sample_options(), &live)
        .expect("generation");

    assert_eq!(result.text, "hello");
}

#[test]
fn provider_media_cardinality_rejection_does_not_poison_worker() {
    let (options_tx, options_rx) = mpsc::channel();
    let provider = ModelProvider::recording_for_route_tests(options_tx);

    let err = provider
        .generate_with_media_and_videos_declared(
            "bad".to_string(),
            sample_options(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            crate::server::media::MediaRequestMetadata::new(1, 0, 0, 0, 0, 0),
        )
        .expect_err("declared image that resolved to zero payloads must reject");
    assert!(
        err.to_string()
            .contains("image resolution cardinality mismatch")
    );
    assert!(
        options_rx.try_recv().is_err(),
        "rejected request must not dispatch to the worker"
    );

    let result = provider
        .generate("good".to_string(), sample_options())
        .expect("same live worker must serve the next valid request");
    assert_eq!(result.text, "");
    assert_eq!(
        options_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("valid request must dispatch to the worker")
            .max_tokens,
        1
    );
}

#[test]
fn single_stream_queue_reservation_enforces_max_and_releases_on_drop() {
    let metrics = Arc::new(BatchMetrics::new());
    let reservation = SingleStreamQueueReservation::try_new(metrics.clone(), 1).unwrap();
    assert_eq!(metrics.queue_depth(), 1);
    assert!(SingleStreamQueueReservation::try_new(metrics.clone(), 1).is_err());
    drop(reservation);
    assert_eq!(metrics.queue_depth(), 0);
}

#[test]
fn single_stream_queue_reservation_releases_after_failed_send() {
    let metrics = Arc::new(BatchMetrics::new());
    let reservation = SingleStreamQueueReservation::try_new(metrics.clone(), 1).unwrap();
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    drop(request_rx);
    let (response_tx, _response_rx) = mpsc::channel();

    let send = request_tx.send(ModelRequest::Generate {
        prompt: "hello".to_string(),
        prompt_token_ids: None,
        options: sample_options(),
        runtime: None,
        images: Vec::new(),
        audio: Vec::new(),
        videos: Vec::new(),
        media: crate::server::media::MediaRequestMetadata::default(),
        queue_reservation: Some(reservation),
        response_tx,
        cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    });

    assert!(send.is_err());
    drop(send);
    assert_eq!(metrics.queue_depth(), 0);
}

#[test]
fn single_stream_queue_reservation_releases_on_dequeue_before_processing() {
    let metrics = Arc::new(BatchMetrics::new());
    let reservation = SingleStreamQueueReservation::try_new(metrics.clone(), 1).unwrap();
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let (response_tx, _response_rx) = mpsc::channel();

    request_tx
        .send(ModelRequest::Generate {
            prompt: "hello".to_string(),
            prompt_token_ids: None,
            options: sample_options(),
            runtime: None,
            images: Vec::new(),
            audio: Vec::new(),
            videos: Vec::new(),
            media: crate::server::media::MediaRequestMetadata::default(),
            queue_reservation: Some(reservation),
            response_tx,
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
        .unwrap();

    assert_eq!(metrics.queue_depth(), 1);
    let request = request_rx.recv().unwrap();
    match request {
        ModelRequest::Generate {
            queue_reservation, ..
        } => {
            drop(queue_reservation);
        }
        ModelRequest::PromptCacheWarmup { .. } => panic!("unexpected warm-up"),
        ModelRequest::Shutdown => panic!("unexpected shutdown"),
    }
    assert_eq!(metrics.queue_depth(), 0);
}

#[test]
fn pre_reserved_single_stream_enqueue_does_not_double_reserve() {
    let metrics = Arc::new(BatchMetrics::new());
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let (worker_handle, worker_exit) = observe_worker_exit(std::thread::spawn(|| {}));
    let provider = ModelProvider {
        request_tx,
        model_id: "test-model".to_string(),
        created_at: 0,
        loaded: Arc::new(AtomicBool::new(true)),
        snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
        paged_sliding_capable: Arc::new(AtomicBool::new(false)),
        chat_unavailable: Arc::new(AtomicBool::new(false)),
        batch_metrics: metrics.clone(),
        batch_observability: Arc::new(BatchObservability::new()),
        max_queue_depth: 1,
        request_memory_admission: false,
        single_stream_queue_admission: Arc::new(AtomicBool::new(true)),
        sleeping: Arc::new(AtomicBool::new(false)),
        prompt_cache: None,
        prompt_tokenizer: None,
        decode_hang_timeout: DECODE_HANG_TIMEOUT,
        worker_exit,
        _worker_handle: worker_handle,
        wait_for_watcher_on_drop: false,
    };

    let queue_reservation = provider.reserve_single_stream_queue_slot().unwrap();
    assert_eq!(metrics.queue_depth(), 1);

    let _response_rx = provider
        .send_generate_request_with_cancellation_and_metadata(
            "hello".to_string(),
            sample_options(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            crate::server::media::MediaRequestMetadata::default(),
            Arc::new(AtomicBool::new(false)),
            None,
            QueueReservationMode::PreReserved(queue_reservation),
        )
        .unwrap();

    assert_eq!(metrics.queue_depth(), 1);
    let request = request_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    match request {
        ModelRequest::Generate {
            queue_reservation, ..
        } => drop(queue_reservation),
        ModelRequest::PromptCacheWarmup { .. } => panic!("unexpected warm-up"),
        ModelRequest::Shutdown => panic!("unexpected shutdown"),
    }
    assert_eq!(metrics.queue_depth(), 0);
}

#[test]
fn scheduler_paths_do_not_create_single_stream_reservations() {
    let (worker_handle, worker_exit) = observe_worker_exit(std::thread::spawn(|| {}));
    let provider = ModelProvider {
        request_tx: mpsc::channel::<ModelRequest>().0,
        model_id: "test-model".to_string(),
        created_at: 0,
        loaded: Arc::new(AtomicBool::new(true)),
        snapshot_reuse_capable: Arc::new(AtomicBool::new(false)),
        paged_sliding_capable: Arc::new(AtomicBool::new(false)),
        chat_unavailable: Arc::new(AtomicBool::new(false)),
        batch_metrics: Arc::new(BatchMetrics::new()),
        batch_observability: Arc::new(BatchObservability::new()),
        max_queue_depth: 0,
        request_memory_admission: false,
        single_stream_queue_admission: Arc::new(AtomicBool::new(false)),
        sleeping: Arc::new(AtomicBool::new(false)),
        prompt_cache: None,
        prompt_tokenizer: None,
        decode_hang_timeout: DECODE_HANG_TIMEOUT,
        worker_exit,
        _worker_handle: worker_handle,
        wait_for_watcher_on_drop: false,
    };

    assert!(
        provider
            .reserve_single_stream_queue_slot()
            .unwrap()
            .is_none()
    );
    assert_eq!(provider.batch_metrics.queue_depth(), 0);
}

#[test]
fn ordered_media_stripping_is_scoped_to_audio_requests() {
    let marker = "<|mlxcel_ordered_user_text_1|>";
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {{"{marker}": 42}},
                "merges": []
            }}
        }}"#
    );
    let tokenizer =
        MlxcelTokenizer::HuggingFace(tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap());

    let direct = tokenizer
        .encode(marker, true)
        .unwrap()
        .into_iter()
        .map(|token| token as i32)
        .collect::<Vec<_>>();
    assert!(
        tokenize_prompt_for_generation_with_ordered_media(&tokenizer, marker, true).is_err(),
        "audio requests must reject an injected private-prefix lookalike"
    );
    assert_eq!(
        tokenize_prompt_for_generation(&tokenizer, marker).unwrap(),
        direct,
        "text/image requests must follow the unchanged direct tokenizer path"
    );
}

// ── validated_decode_hang_timeout tests ─────────────────────────

/// A non-zero timeout must be returned as-is without any warning.
#[test]
fn validated_decode_hang_timeout_returns_configured_value_for_nonzero() {
    let dur = validated_decode_hang_timeout(600);
    assert_eq!(dur, Duration::from_secs(600));
}

/// A timeout of 0 is invalid (would instantly expire every request). The
/// function must return the built-in fallback rather than 0.
#[test]
fn validated_decode_hang_timeout_uses_fallback_when_timeout_is_zero() {
    let dur = validated_decode_hang_timeout(0);
    // Must NOT be zero — that would instantly expire every request.
    assert_ne!(dur, Duration::ZERO);
    // Must be the documented fallback constant.
    assert_eq!(dur, DECODE_HANG_TIMEOUT);
}

#[test]
fn live_runtime_defaults_preserve_the_startup_zero_timeout_fallback() {
    let config = crate::server::ServerConfig {
        decode_timeout_seconds: 0,
        ..crate::server::ServerConfig::default()
    };
    let live = config.live_settings();

    assert_eq!(live.timeout_seconds, DECODE_HANG_TIMEOUT.as_secs());
    assert_eq!(
        RequestRuntimeDefaults::from_live(&live).decode_timeout,
        DECODE_HANG_TIMEOUT
    );
}

// ── Long-prefill regression tests ───────────────────────────────

/// A slow client is handed the newest preview where the first one was queued,
/// and always before the end of the run.
#[test]
fn previews_reach_the_handler_as_snapshot_tokens() {
    let (tx, rx) = mpsc::channel();
    let slot = PreviewSlot::default();
    for text in ["one", "one two"] {
        assert!(slot.offer(text.to_string(), &tx));
    }
    tx.send(GenerateEvent::Error("end".to_string())).unwrap();
    let mut seen = Vec::new();
    let end = drain_generation_events_with_prefill(
        rx,
        Duration::from_secs(5),
        |text, meta, _| seen.push((text, meta.diffusion_snapshot)),
        |_| {},
    );
    assert_eq!(seen, [("one two".to_string(), true)]);
    assert_eq!(end.unwrap_err().to_string(), "end");
}

/// Verifies that `drain_generation_events_impl` (the private core loop used by
/// every drain function) does not apply any timeout during the prefill phase
/// (before the first token arrives). A prompt with 32k tokens may take tens of
/// seconds to prefill on real hardware; before a coarse timeout was
/// applied uniformly across both phases and would prematurely abort such
/// requests.
///
/// The test calls the production [`drain_generation_events_impl`] directly via
/// `pub(super)` visibility so a regression in either phase's recv strategy
/// surfaces here rather than silently bypassing this safety check.
#[test]
fn drain_generation_events_impl_survives_long_prefill_before_first_token() {
    use std::thread;

    use super::drain_generation_events_impl;

    // Create a std::sync::mpsc channel that mimics the model worker's
    // response_tx / response_rx pair.
    let (tx, rx) = mpsc::channel::<GenerateEvent>();

    // Simulate the model worker: hold for 80 ms (long prefill) then send the
    // first token followed by Done. The exact delay is well below any
    // reasonable Phase-2 bound but high enough that any Phase-1 timeout in
    // the production code would expire here.
    let worker = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        tx.send(GenerateEvent::Token(
            "first".to_string(),
            TokenMeta::default(),
        ))
        .expect("send token");
        tx.send(GenerateEvent::Done(GenerationResult {
            generated_token_ids: Vec::new(),
            text: "first".to_string(),
            prompt_tokens: 32768,
            completion_tokens: 1,
            generation_time_ms: 80,
            prompt_eval_ms: 79,
            generation_only_ms: 1,
            decode_window_tokens: Some(0),
            finish_reason: "stop".to_string(),
            ran_to_end: true,
            stop_kind: StopKind::Eos,
            logprobs: None,
            cached_tokens: 0,
            structured_output: None,
            speculative: None,
        }))
        .expect("send done");
    });

    // Phase-2 timeout used here (5 s) is much larger than the synthetic
    // 80 ms prefill so the only thing under test is whether Phase 1 waits
    // without a timeout. If Phase 1 ever applied this 5 s as a recv_timeout
    // we would still pass — the meaningful regression to catch is a Phase-1
    // bound *shorter* than the 80 ms prefill, which is exactly what the
    // pre-issue- code did.
    let mut received_tokens: Vec<String> = Vec::new();
    let mut final_result: Option<GenerationResult> = None;

    let result = drain_generation_events_impl(&rx, Duration::from_secs(5), |event| match event {
        GenerateEvent::Token(t, _) => {
            received_tokens.push(t);
            Ok(None)
        }
        GenerateEvent::TokenWithLogprobs(t, _, _) => {
            received_tokens.push(t);
            Ok(None)
        }
        GenerateEvent::Prefill(_) => Ok(None),
        GenerateEvent::Done(r) => {
            final_result = Some(r.clone());
            Ok(Some(r))
        }
        GenerateEvent::Error(e) => Err(anyhow::anyhow!(e)),
        GenerateEvent::Admitted | GenerateEvent::Preview(_) => Ok(None),
        GenerateEvent::RequestMemoryRejected(e) => Err(anyhow::Error::new(e)),
    })
    .expect("drain_generation_events_impl must not error during long prefill");

    worker.join().expect("worker thread must not panic");

    assert_eq!(received_tokens, vec!["first"]);
    assert!(final_result.is_some(), "Done event must arrive");
    assert_eq!(result.prompt_tokens, 32768, "prompt_tokens must be 32768");
    assert_eq!(result.completion_tokens, 1);
    assert_eq!(result.finish_reason, "stop");
}

// ── Phase 2 decode hang regression test ─────────────────────────

/// Verifies that `drain_generation_events_impl` correctly detects a Phase 2
/// (decode phase) hang: once the first token has arrived, any subsequent wait
/// that exceeds `decode_hang_timeout` must return an error rather than blocking
/// forever.
///
/// The test sends a `Token` event (entering Phase 2), then withholds further
/// events beyond the timeout. The function must return an `Err` whose message
/// mentions "decode" or "hang" or the timeout duration.
///
/// Regression guard: if `recv_timeout` in the Phase 2 branch is ever replaced
/// with an unconstrained `recv()`, this test will hang the test runner rather
/// than pass — making the regression impossible to miss.
#[test]
fn drain_generation_events_impl_detects_phase2_decode_hang() {
    use std::thread;

    use super::drain_generation_events_impl;

    // Use a very short timeout so the test completes in well under a second.
    let decode_hang_timeout = Duration::from_millis(150);

    let (tx, rx) = mpsc::channel::<GenerateEvent>();

    // Leak one sender clone so the channel never disconnects: Phase 2's
    // recv_timeout then fires deterministically. The original held the
    // sender alive with a 200 ms timed sleep, which raced the 150 ms timeout
    // against scheduler noise on a loaded runner (nightly 41227995596): when
    // the main thread was slow to enter Phase 2, the drop won, the channel
    // disconnected first, and drain returned ChatWorkerGoneError, whose
    // message carries no hang text and flipped the message assertion.
    std::mem::forget(tx.clone());

    // Send one Token event to transition into Phase 2; no further events
    // will arrive — simulating a worker that goes silent after producing
    // the first token.
    let worker = thread::spawn(move || {
        tx.send(GenerateEvent::Token(
            "first".to_string(),
            TokenMeta::default(),
        ))
        .expect("send first token");
        // The worker's own sender drops here; the leaked clone above keeps
        // the channel connected so the timeout path is the only outcome.
    });

    let mut received_tokens: Vec<String> = Vec::new();

    let result = drain_generation_events_impl(&rx, decode_hang_timeout, |event| match event {
        GenerateEvent::Token(t, _) => {
            received_tokens.push(t);
            Ok(None)
        }
        GenerateEvent::TokenWithLogprobs(t, _, _) => {
            received_tokens.push(t);
            Ok(None)
        }
        GenerateEvent::Prefill(_) => Ok(None),
        GenerateEvent::Done(r) => Ok(Some(r)),
        GenerateEvent::Error(e) => Err(anyhow::anyhow!(e)),
        GenerateEvent::Admitted | GenerateEvent::Preview(_) => Ok(None),
        GenerateEvent::RequestMemoryRejected(e) => Err(anyhow::Error::new(e)),
    });

    worker.join().expect("worker thread must not panic");

    // The first token must have been delivered before the timeout triggered.
    assert_eq!(
        received_tokens,
        vec!["first"],
        "first token must be forwarded before hang is detected"
    );

    // Phase 2 must have timed out and returned an error.
    let err = result.expect_err("Phase 2 hang must produce an Err");
    let msg = err.to_string();
    assert!(
        msg.contains("hang") || msg.contains("decode") || msg.contains("150"),
        "error message must describe the decode hang; got: {msg}"
    );
}

#[test]
fn request_memory_admission_preserves_typed_rejection_and_context_errors() {
    use crate::execution::request_memory::RequestMemoryRejection;
    let (sender, receiver) = mpsc::channel();
    sender
        .send(GenerateEvent::RequestMemoryRejected(
            RequestMemoryRejection {
                estimated_bytes: 11,
                budget_bytes: 10,
            },
        ))
        .unwrap();
    let cancelled = AtomicBool::new(false);
    let error = await_request_admission(&receiver, &cancelled).unwrap_err();
    assert_eq!(
        error
            .downcast_ref::<RequestMemoryRejection>()
            .unwrap()
            .estimated_bytes,
        11
    );
    sender
        .send(GenerateEvent::Error(
            "prompt exceeds the available context size".into(),
        ))
        .unwrap();
    let error = await_request_admission(&receiver, &cancelled).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("exceeds the available context size")
    );
    sender.send(GenerateEvent::Admitted).unwrap();
    assert!(await_request_admission(&receiver, &cancelled).is_ok());
}

#[tokio::test]
async fn request_memory_admission_http_abandonment_cancels_pending_worker() {
    let mut options = sample_options();
    let cancelled = Arc::new(AtomicBool::new(false));
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
    let (sender, receiver) = mpsc::channel();
    let worker_cancelled = cancelled.clone();
    let worker =
        tokio::task::spawn_blocking(move || await_request_admission(&receiver, &worker_cancelled));
    drop(waiter);
    assert!(cancelled.load(Ordering::Acquire));
    let error = tokio::time::timeout(Duration::from_secs(2), worker)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"));
    drop(sender);
}

#[tokio::test]
async fn request_memory_admission_sender_exit_releases_http_waiter() {
    let mut options = sample_options();
    let cancelled = Arc::new(AtomicBool::new(false));
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
    drop(options);
    let error = tokio::time::timeout(Duration::from_secs(2), waiter.wait())
        .await
        .unwrap()
        .unwrap_err();
    assert!(error.downcast_ref::<ChatWorkerGoneError>().is_some());
    assert!(cancelled.load(Ordering::Acquire));
}

#[tokio::test]
async fn request_memory_admission_ack_does_not_cancel_generation() {
    let mut options = sample_options();
    let cancelled = Arc::new(AtomicBool::new(false));
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
    options
        .admission_notification
        .take()
        .unwrap()
        .complete(&Ok(()));
    waiter.wait().await.unwrap();
    assert!(!cancelled.load(Ordering::Acquire));
}

#[test]
fn request_memory_admission_excludes_nonlocal_and_speculative_workers() {
    use crate::distributed::disaggregated::ServingMode;
    assert!(request_memory_worker_path_supported(
        false,
        1,
        ServingMode::Hybrid,
        false
    ));
    // Router currently uses the same local worker loop as Hybrid.
    assert!(request_memory_worker_path_supported(
        false,
        1,
        ServingMode::Router,
        false
    ));
    for (pipeline, tp_size, mode, speculation) in [
        (true, 1, ServingMode::Hybrid, false),
        (false, 2, ServingMode::Hybrid, false),
        (false, 0, ServingMode::Hybrid, false),
        (false, 1, ServingMode::PrefillOnly, false),
        (false, 1, ServingMode::DecodeOnly, false),
        (false, 1, ServingMode::Hybrid, true),
    ] {
        assert!(!request_memory_worker_path_supported(
            pipeline,
            tp_size,
            mode,
            speculation
        ));
    }
}

#[tokio::test]
async fn request_memory_admission_bypassed_worker_needs_no_admitted_event() {
    use crate::distributed::disaggregated::ServingMode;
    for (pipeline, tp_size, mode, speculation, metal_gpu, single_slot) in [
        (true, 1, ServingMode::Hybrid, false, true, true),
        (false, 2, ServingMode::Hybrid, false, true, true),
        (false, 1, ServingMode::PrefillOnly, false, true, true),
        (false, 1, ServingMode::DecodeOnly, false, true, true),
        (false, 1, ServingMode::Hybrid, true, true, true),
        (false, 1, ServingMode::Hybrid, false, false, true),
        // A native decode batch uses the scheduler's ordinary paged admission
        // and emits no single-slot request-memory handshake.
        (false, 1, ServingMode::Hybrid, false, true, false),
    ] {
        let (options_tx, _options_rx) = mpsc::channel();
        // This worker emits Done only. Accidentally waiting for Admitted would
        // turn its ordinary result into a protocol error instead of success.
        let mut provider =
            ModelProvider::recording_for_route_tests_with_admission(options_tx, true, 1);
        provider.request_memory_admission = request_memory_provider_wait_enabled(
            request_memory_worker_path_supported(pipeline, tp_size, mode, speculation),
            metal_gpu,
            Some(crate::models::ModelType::NemotronH),
            single_slot,
        );
        let mut options = sample_options();
        let cancelled = Arc::new(AtomicBool::new(false));
        let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
        provider
            .generate("hello".into(), options)
            .expect("unsupported worker must preserve ordinary generation");
        tokio::time::timeout(Duration::from_secs(1), waiter.wait())
            .await
            .expect("bypass must acknowledge immediately")
            .unwrap();
        assert!(!cancelled.load(Ordering::Acquire));
        assert_eq!(provider.batch_metrics.queue_depth(), 0);
    }
}

#[test]
fn request_memory_admission_requires_metal_gpu_and_actual_target_family() {
    use crate::models::ModelType;
    assert!(request_memory_provider_wait_enabled(
        true,
        true,
        Some(ModelType::NemotronH),
        true
    ));
    assert!(!request_memory_provider_wait_enabled(
        true,
        false,
        Some(ModelType::NemotronH),
        true
    ));
    assert!(!request_memory_provider_wait_enabled(
        false,
        true,
        Some(ModelType::NemotronH),
        true
    ));
    assert!(!request_memory_provider_wait_enabled(
        true,
        true,
        Some(ModelType::Llama),
        true
    ));
    assert!(!request_memory_provider_wait_enabled(
        true,
        true,
        Some(ModelType::NemotronH),
        false
    ));
    assert!(!request_memory_provider_wait_enabled(
        true, true, None, true
    ));
}

#[test]
fn request_memory_admission_legacy_sequential_scheduler_has_matching_scope() {
    use crate::models::ModelType;
    assert!(legacy_request_memory_admission_enabled(
        1,
        true,
        Some(ModelType::NemotronH)
    ));
    for (tp_size, metal_gpu, model_type) in [
        (2, true, Some(ModelType::NemotronH)),
        (0, true, Some(ModelType::NemotronH)),
        (1, false, Some(ModelType::NemotronH)),
        (1, true, Some(ModelType::Llama)),
        (1, true, None),
    ] {
        assert!(!legacy_request_memory_admission_enabled(
            tp_size, metal_gpu, model_type
        ));
    }
}

#[tokio::test]
async fn request_memory_admission_legacy_provider_preserves_preheader_rejection() {
    let (options_tx, _options_rx) = mpsc::channel();
    let mut provider = ModelProvider::memory_admission_for_route_tests(options_tx);
    provider.request_memory_admission =
        legacy_request_memory_admission_enabled(1, true, Some(crate::models::ModelType::NemotronH));
    let mut options = sample_options();
    options.max_tokens = 64;
    let cancelled = Arc::new(AtomicBool::new(false));
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
    let error = provider.generate("oversized".into(), options).unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::execution::request_memory::RequestMemoryRejection>()
            .is_some()
    );
    let error = tokio::time::timeout(Duration::from_secs(1), waiter.wait())
        .await
        .unwrap()
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::execution::request_memory::RequestMemoryRejection>()
            .is_some()
    );
    assert!(cancelled.load(Ordering::Acquire));
    assert_eq!(provider.batch_metrics.queue_depth(), 0);
    let mut options = sample_options();
    options.max_tokens = 1;
    assert!(provider.generate("short".into(), options).is_ok());
}

/// A provider over a hand-rolled worker thread, for the shutdown tests.
fn provider_with_worker(
    request_tx: mpsc::Sender<ModelRequest>,
    worker_handle: std::thread::JoinHandle<()>,
) -> ModelProvider {
    let (worker_handle, worker_exit) = observe_worker_exit(worker_handle);
    ModelProvider {
        request_tx,
        model_id: "test-model".to_string(),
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

#[test]
fn shutdown_and_wait_joins_a_cooperative_worker_and_is_idempotent() {
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let worker = std::thread::spawn(move || {
        while let Ok(request) = request_rx.recv() {
            if matches!(request, ModelRequest::Shutdown) {
                break;
            }
        }
    });
    let provider = provider_with_worker(request_tx, worker);
    assert!(!provider.worker_exit_observed());

    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("a cooperative worker exits");
    assert!(provider.worker_exit_observed());

    // The worker is gone and its request channel is closed: a second call
    // neither errors nor waits.
    let started = std::time::Instant::now();
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("a second shutdown is a no-op");
    assert!(started.elapsed() < Duration::from_secs(5));
}

/// A role loop leaves the request channel to the pump (#4263), which must
/// still answer a request and hear the shutdown; before it existed both hung.
#[test]
fn a_role_node_refuses_generation_and_hears_the_shutdown() {
    use crate::server::serving_role::{RequestPump, ServingRole, ServingRoleError};

    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let worker = std::thread::spawn(move || {
        let stop = tokio_util::sync::CancellationToken::new();
        // This provider was built without the role, so it queues the request
        // below and the pump has to answer it.
        let _pump = RequestPump::start(
            ServingRole::Decode,
            request_rx,
            stop.clone(),
            Arc::new(BatchMetrics::new()),
        );
        futures::executor::block_on(stop.cancelled());
    });
    let provider = provider_with_worker(request_tx, worker);
    let raced = provider
        .generate("hello".into(), sample_options())
        .unwrap_err();
    assert!(ServingRoleError::message_of(&raced).is_some(), "{raced:#}");

    provider
        .batch_metrics
        .publish_serving_role(Some(ServingRole::Decode));
    let refused = provider
        .generate("hello".into(), sample_options())
        .unwrap_err();
    assert!(refused.is::<ServingRoleError>());
    // The call every streaming route makes before its SSE headers.
    let refused = provider.reserve_single_stream_queue_slot().err().unwrap();
    assert!(refused.is::<ServingRoleError>());

    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("the pump turns the shutdown into a stop");
}

#[test]
fn shutdown_and_wait_returns_ok_at_once_for_a_worker_that_already_exited() {
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let worker = std::thread::spawn(move || drop(request_rx));
    let provider = provider_with_worker(request_tx, worker);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !provider.worker_exit_observed() {
        assert!(
            std::time::Instant::now() < deadline,
            "worker exit was not observed"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // A zero timeout can only succeed when the exit was already observed, and
    // the closed request channel is not reported as an error.
    provider
        .shutdown_and_wait(Duration::ZERO)
        .expect("an exited worker needs no wait");
}

#[test]
fn shutdown_and_wait_reports_a_worker_panic_during_teardown() {
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let worker = std::thread::spawn(move || {
        let _ = request_rx.recv();
        panic!("teardown boom");
    });
    let provider = provider_with_worker(request_tx, worker);

    let message = provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect_err("a panicking worker is an error")
        .to_string();
    assert!(
        message.starts_with("server model worker panicked: "),
        "{message}"
    );
    assert!(message.contains("teardown boom"), "{message}");
    assert!(provider.worker_exit_observed());
}

#[test]
fn shutdown_and_wait_times_out_on_a_worker_that_ignores_shutdown() {
    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        // Take the shutdown request and ignore it until the test lets go.
        let _ = request_rx.recv();
        let _ = release_rx.recv();
    });
    let provider = provider_with_worker(request_tx, worker);

    let started = std::time::Instant::now();
    let message = provider
        .shutdown_and_wait(Duration::from_secs(1))
        .expect_err("a worker that never exits is an error")
        .to_string();
    let elapsed = started.elapsed();
    assert_eq!(message, "server model worker did not exit within 1s");
    assert!(elapsed >= Duration::from_secs(1), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(30), "{elapsed:?}");
    assert!(!provider.worker_exit_observed());

    release_tx
        .send(())
        .expect("worker is parked on the release channel");
    provider
        .shutdown_and_wait(Duration::from_secs(5))
        .expect("the released worker exits");
    assert!(provider.worker_exit_observed());
}

/// Serialises the MLX-allocator test below against the other cases in this
/// file. The allocator is process-global, so the assertion is a relative
/// delta with slack, never `cache_bytes == 0`.
static MLX_MEMORY_SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn observe_worker_exit_releases_the_workers_mlx_cache() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _serial = MLX_MEMORY_SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    // A big enough allocation that the parked buffers dominate the noise from
    // whatever else the lib suite is doing on other threads.
    const FLOATS: usize = 8 * 1024 * 1024;
    const FOOTPRINT_BYTES: u64 = (FLOATS * std::mem::size_of::<f32>()) as u64;

    // Start from a drained cache so `baseline` is a real floor.
    mlxcel_core::memory::clear_cache();
    let baseline = mlxcel_core::memory::snapshot().cache_bytes;

    let (request_tx, request_rx) = mpsc::channel::<ModelRequest>();
    let (parked_tx, parked_rx) = mpsc::channel::<u64>();
    let worker = std::thread::spawn(move || {
        let values = vec![1.0f32; FLOATS];
        let array = mlxcel_core::from_slice_f32(&values, &[FLOATS as i32]);
        mlxcel_core::eval(&array);
        // Dropping the last reference hands the device buffers back to MLX's
        // free-buffer cache, which is exactly what the exit watcher reclaims.
        drop(array);
        drop(values);
        let _ = parked_tx.send(mlxcel_core::memory::snapshot().cache_bytes);
        // Stay alive until the test asks for shutdown, so the watcher's clear
        // runs on a cache that actually holds this worker's buffers.
        let _ = request_rx.recv();
    });
    let provider = provider_with_worker(request_tx, worker);

    let parked = parked_rx
        .recv_timeout(Duration::from_secs(60))
        .expect("the worker parks its buffers in the MLX cache");
    if parked < baseline.saturating_add(FOOTPRINT_BYTES / 2) {
        // MLX's no-gpu CPU allocator returns 0 from `get_cache_memory()` by
        // upstream design, so there is nothing to observe on that backend.
        eprintln!(
            "skipped: cache_bytes reads {parked} against a {baseline} baseline after parking \
             a {FOOTPRINT_BYTES}-byte array; this MLX backend does not track the free-buffer cache"
        );
        return;
    }

    provider
        .shutdown_and_wait(Duration::from_secs(60))
        .expect("the worker exits when asked");
    assert!(provider.worker_exit_observed());
    let after = mlxcel_core::memory::snapshot().cache_bytes;

    assert!(
        after.saturating_add(FOOTPRINT_BYTES / 2) < parked,
        "the worker exit left {after} bytes in the MLX cache against {parked} bytes parked by a \
         {FOOTPRINT_BYTES}-byte array ({baseline} before the worker ran); the exit watcher must \
         clear the cache after the join returns"
    );
}

fn media_admission_options() -> crate::server::ServerGenerateOptions {
    let mut options = sample_options();
    super::AdmissionNotification::install_expanded_check(
        &mut options,
        Some(super::ExpandedPromptCheck::new(128, 128)),
    );
    options
}

fn send_test_media(
    provider: &ModelProvider,
    options: crate::server::ServerGenerateOptions,
    cancelled: Arc<AtomicBool>,
) -> anyhow::Result<mpsc::Receiver<GenerateEvent>> {
    provider.send_generate_request_with_cancellation_and_metadata(
        "image prompt".into(),
        options,
        vec![vec![0]],
        Vec::new(),
        Vec::new(),
        crate::server::media::MediaRequestMetadata::from_resolved(1, 0, 0),
        cancelled,
        None,
        QueueReservationMode::Auto,
    )
}

#[tokio::test]
async fn failed_media_dispatch_reaches_the_http_waiter() {
    let (request_tx, request_rx) = mpsc::channel();
    drop(request_rx);
    let provider = provider_with_worker(request_tx, std::thread::spawn(|| {}));
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut options = media_admission_options();
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());

    let err = send_test_media(&provider, options, cancelled).unwrap_err();
    assert!(err.is::<ChatWorkerGoneError>());
    let err = waiter.wait().await.unwrap_err();
    assert!(err.is::<ChatWorkerGoneError>());
}

#[tokio::test]
async fn stalled_media_admission_times_out_and_cancels_the_worker_request() {
    let (request_tx, request_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let request = request_rx.recv().unwrap();
        let _ = release_rx.recv_timeout(Duration::from_secs(2));
        drop(request);
    });
    let mut provider = provider_with_worker(request_tx, worker);
    provider.decode_hang_timeout = Duration::from_millis(10);
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut options = media_admission_options();
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());

    let err = send_test_media(&provider, options, cancelled.clone()).unwrap_err();
    assert!(err.to_string().contains("did not complete media admission"));
    assert!(cancelled.load(Ordering::Acquire));
    let err = waiter.wait().await.unwrap_err();
    assert!(err.to_string().contains("did not complete media admission"));
    let _ = release_tx.send(());
}

#[tokio::test]
async fn worker_media_preparation_error_stays_on_the_generation_channel() {
    let (request_tx, request_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let ModelRequest::Generate {
            mut options,
            response_tx,
            ..
        } = request_rx.recv().unwrap()
        else {
            panic!("expected generation");
        };
        let admission = super::AdmissionNotification::take_expanded_check(&mut options).unwrap();
        response_tx
            .send(GenerateEvent::Error("invalid image".into()))
            .unwrap();
        drop(admission);
    });
    let provider = provider_with_worker(request_tx, worker);
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut options = media_admission_options();
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());

    let response = send_test_media(&provider, options, cancelled).unwrap();
    waiter.wait().await.unwrap();
    let err = drain_generation_events(response, DECODE_HANG_TIMEOUT, |_| {}).unwrap_err();
    assert_eq!(err.to_string(), "invalid image");
}

#[test]
fn count_only_media_job_stops_when_its_owner_drops() {
    let (request_tx, request_rx) = mpsc::channel();
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let ModelRequest::Generate {
            options,
            cancelled,
            response_tx,
            ..
        } = request_rx.recv().unwrap()
        else {
            panic!("expected generation");
        };
        assert!(options.count_prompt_only);
        started_tx.send(cancelled).unwrap();
        // Keep the response lane open while the provider observes cancellation.
        let _ = release_rx.recv_timeout(Duration::from_secs(2));
        drop(response_tx);
    });
    let provider = provider_with_worker(request_tx, worker);
    provider.batch_metrics.publish_prompt_admission_bound(None);
    let owner = super::CancelOnDrop::default();
    let cancelled = owner.token();
    let count = std::thread::spawn(move || {
        provider.count_prompt_tokens_with_media(
            "image prompt".into(),
            sample_options(),
            vec![vec![0]],
            Vec::new(),
            Vec::new(),
            crate::server::media::MediaRequestMetadata::from_resolved(1, 0, 0),
            &crate::server::ServerConfig::default().live_settings(),
            cancelled,
        )
    });
    let worker_token = started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(owner);
    assert!(worker_token.load(Ordering::Acquire));
    let err = count.join().unwrap().unwrap_err();
    assert!(err.to_string().contains("cancelled"));
    let _ = release_tx.send(());
}

#[test]
fn media_count_still_reaches_a_worker_without_scheduler_admission() {
    // Dedicated Florence-2 / Nemotron-Parse loops never publish scheduler
    // admission. Their media count keeps working as before compaction: the
    // count-only job reaches the worker, which answers it as a one-token
    // generation, so `count_tokens` and `input_tokens` do not start failing.
    let (options_tx, options_rx) = mpsc::channel();
    let provider = ModelProvider::recording_for_route_tests(options_tx);
    assert!(!provider.can_check_expanded_prompt());
    provider
        .count_prompt_tokens_with_media(
            "image prompt".into(),
            sample_options(),
            vec![vec![0]],
            Vec::new(),
            Vec::new(),
            crate::server::media::MediaRequestMetadata::from_resolved(1, 0, 0),
            &crate::server::ServerConfig::default().live_settings(),
            Arc::new(AtomicBool::new(false)),
        )
        .expect("count answered by the worker");
    let dispatched = options_rx.try_recv().expect("count reached the worker");
    assert!(dispatched.count_prompt_only);
    assert_eq!(dispatched.max_tokens, 1);
}

#[tokio::test]
async fn worker_abandoning_queued_media_does_not_acknowledge_admission() {
    let (request_tx, request_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || drop(request_rx.recv().unwrap()));
    let provider = provider_with_worker(request_tx, worker);
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut options = media_admission_options();
    let waiter = AdmissionWaiter::arm(&mut options, cancelled.clone());
    let err = send_test_media(&provider, options, cancelled).unwrap_err();
    assert!(err.is::<ChatWorkerGoneError>());
    assert!(waiter.wait().await.unwrap_err().is::<ChatWorkerGoneError>());
}

#[test]
fn summary_cancellation_interrupts_the_request_memory_wait() {
    let (response_tx, response_rx) = mpsc::channel();
    let owner = super::CancelOnDrop::default();
    let cancelled = owner.token();
    let (ready_tx, ready_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        ready_tx.send(()).unwrap();
        await_request_admission(&response_rx, &cancelled)
    });
    ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    drop(owner);
    let err = waiter.join().unwrap().unwrap_err();
    assert!(
        err.to_string()
            .contains("cancelled before memory admission")
    );
    drop(response_tx);
}
