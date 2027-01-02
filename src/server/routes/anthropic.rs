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

//! HTTP handlers for the Anthropic Messages API.
//!
//! Ported from upstream mlx-vlm `server/anthropic.py` (PR #1196, commit
//! `313ad22`) plus the tool-call image-handling fix (PR #1200, commit
//! `f2e19de`).
//!
//! Endpoints:
//!
//! - `POST /v1/messages`               — create a message (sync or streaming)
//! - `POST /v1/messages/count_tokens`  — count prompt tokens for a request
//!
//! The handlers are intentionally thin: the inbound/outbound translation
//! lives in [`crate::server::anthropic_translator`], the SSE encoding in
//! [`crate::server::streaming_anthropic`], and the actual generation reuses
//! the existing chat building blocks (`prepare_chat_request_with_cache`,
//! `build_generate_options`, `tool_calls::*`). Only the Anthropic envelope
//! sequencing is new here.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use crate::server::AppState;
use crate::server::anthropic_translator::{
    AnthropicTranslated, anthropic_request_to_chat, anthropic_request_to_chat_with_groups,
    anthropic_stop_reason, apply_stop_sequences, build_content_blocks, short_uuid,
    thinking_enabled,
};
use crate::server::chat_request::{PreparedChatRequest, request_has_effective_input};
use crate::server::config::ReasoningBudgetOverride;
use crate::server::model_provider::{ChatWorkerGoneError, QueueFullError};
use crate::server::qwen4_output_markers::{
    ShapingText, ThinkControls, feed_with_provenance, stream_controls,
};
use crate::server::stream_session::PendingStream;
use crate::server::streaming::sse_response;
use crate::server::streaming_anthropic::{
    AnthropicBlockEmitter, AnthropicMessageStart, AnthropicToolStream,
    anthropic_sse_channel_resumable,
};
use crate::server::thinking_budget::{pick_budget_alias, resolve_request_budget};
use crate::server::tool_calls;
use crate::server::types::anthropic_request::AnthropicRequest;
use crate::server::types::anthropic_response::{
    AnthropicErrorResponse, AnthropicMessageResponse, AnthropicUsage,
};
use crate::server::types::anthropic_stream::{
    AnthropicMessageDeltaBody, AnthropicMessageDeltaUsage, AnthropicStreamError,
    AnthropicStreamEvent,
};

use super::chat::{
    MAX_TOOLS, SharedConstraint, build_chat_constraint, build_generate_options_with_live,
    build_prompt_cache_request_context, is_prompt_primed_open_thinking, parse_priority_header,
    validate_chat_tool_inputs,
};

/// Render a media-capability rejection from the HTTP boundary in this route's
/// Anthropic error envelope.
///
/// A per-modality refusal ("this checkpoint has no audio tower at all") is a
/// capability gap the client cannot act on, and keeps the
/// `501 not_supported_error` shape issue #1451 gave it. The video+audio
/// *combination* refusal is not a capability gap: each modality is accepted on
/// its own and only the pair has no merge path, so the client fixes it by
/// dropping one of the two parts. That is a request error, and it keeps the
/// boundary's own `400 invalid_request_error`.
///
/// The combination arm is unreachable through this route today, and is written
/// anyway rather than left for later. `AnthropicContentBlock` has no video or
/// audio variant, so an inbound `/v1/messages` request carries neither and
/// `media_capability_rejection` can only ever hand this function the image
/// refusal. What the arm buys is that the day that schema gains a video block,
/// a client-fixable request error does not arrive as a `501` saying the
/// checkpoint cannot do it. The cost is one status comparison.
/// The media refusal for a translated Messages request, if any.
///
/// Wraps [`crate::server::media_capability_rejection`] and adds the one check
/// it cannot make from the translated request: an audio block, which the
/// translator drops, sent to a checkpoint with a stated reason for having no
/// audio encoder (Inkling 2, issue #3376). Every other checkpoint keeps
/// ignoring such a block, as before.
fn anthropic_media_rejection(
    translated: &AnthropicTranslated,
    state: &AppState,
) -> Option<crate::server::types::ErrorResponse> {
    if translated.has_audio_block
        && let Some(reason) = state.media_support.audio_refusal
    {
        return Some(crate::server::types::ErrorResponse::not_supported(reason));
    }
    crate::server::media_capability_rejection(
        &translated.chat_request,
        state.media_support,
        state.display_model_id(),
    )
}

fn media_rejection_response(
    rejection: crate::server::types::ErrorResponse,
) -> AnthropicErrorResponse {
    if crate::server::is_combined_video_audio_rejection(&rejection) {
        return AnthropicErrorResponse::new(
            rejection.status,
            rejection.error.message,
            "invalid_request_error",
        );
    }
    AnthropicErrorResponse::new(
        StatusCode::NOT_IMPLEMENTED,
        rejection.error.message,
        "not_supported_error",
    )
}

/// Whether a generation failure is the client's to fix rather than a server
/// fault. The shared classifier decides, so this surface cannot drift from the
/// OpenAI one. Today that is the prompt over the context window (400 there,
/// #1472 and #2894), which Anthropic's API also answers with 400
/// `invalid_request_error`; a 500 `api_error` has its SDKs retry a request
/// that can never fit.
fn is_client_generation_error(err: &anyhow::Error) -> bool {
    super::generation_error_response(err)
        .status
        .is_client_error()
}

fn generation_error_to_response(err: anyhow::Error) -> Response {
    if err
        .downcast_ref::<crate::execution::request_memory::RequestMemoryRejection>()
        .is_some()
    {
        let response = super::generation_error_to_response(err);
        return (
            response.status,
            axum::Json(serde_json::json!({"type": "error", "error": response.error})),
        )
            .into_response();
    }

    if err.downcast_ref::<QueueFullError>().is_some() {
        AnthropicErrorResponse::overloaded("All slots are busy. Please try again later.")
            .into_response()
    } else if err.downcast_ref::<ChatWorkerGoneError>().is_some() {
        AnthropicErrorResponse::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "The chat worker has exited; check the server log.",
            "api_error",
        )
        .into_response()
    } else if let Some(message) = crate::server::serving_role::ServingRoleError::message_of(&err) {
        AnthropicErrorResponse::new(StatusCode::SERVICE_UNAVAILABLE, message, "api_error")
            .into_response()
    } else if is_client_generation_error(&err) {
        AnthropicErrorResponse::bad_request(err.to_string()).into_response()
    } else {
        AnthropicErrorResponse::api_error(format!("Generation failed: {err}")).into_response()
    }
}
use crate::server::request_options::{
    chat_carries_loop_amplifier, resolve_server_max_tokens_with_live,
};

/// The 501 this surface answers when the server cannot generate
/// (`--embeddings` / `--reranking`, or no chat model loaded), in the Anthropic
/// envelope. `/v1/messages` and `/v1/messages/count_tokens` both run it first,
/// so one body gets one answer from either (issue #2337).
fn chat_unavailable_response(state: &AppState) -> Option<Response> {
    super::chat_unavailable_message(state).map(|message| {
        AnthropicErrorResponse::new(StatusCode::NOT_IMPLEMENTED, message, "not_implemented")
            .into_response()
    })
}

/// Unwrap a Messages API request body, or answer its rejection in the
/// Anthropic envelope, with the message and status the OpenAI routes use
/// ([`super::json_rejection_message`], [`super::json_rejection_status`]).
/// `/v1/messages` and `/v1/messages/count_tokens` both run it first, so one
/// body gets one answer from either (issue #2337).
fn parse_anthropic_request(
    request: Result<Json<AnthropicRequest>, JsonRejection>,
) -> Result<AnthropicRequest, AnthropicErrorResponse> {
    request.map(|Json(request)| request).map_err(|rejection| {
        AnthropicErrorResponse::new(
            super::json_rejection_status(&rejection),
            super::json_rejection_message(&rejection),
            "invalid_request_error",
        )
    })
}

/// POST /v1/messages
pub async fn anthropic_messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Result<Json<AnthropicRequest>, JsonRejection>,
) -> Response {
    let request = match parse_anthropic_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let live = state.live();
    if let Some(response) = chat_unavailable_response(&state) {
        return response;
    }
    // See `super::generation_not_available`.
    if let Err(refusal) = state.model_provider.ensure_generates_over_http() {
        return generation_error_to_response(refusal);
    }
    let stream_owner = super::stream::request_stream_owner(&state, &headers);
    let conversation_id = request
        .stream
        .then(|| super::stream::conversation_id_from_headers(&headers))
        .flatten();
    let pending_stream = conversation_id
        .as_deref()
        .map(|id| state.stream_sessions.reserve(id, stream_owner));

    match PendingStream::run(
        pending_stream.as_ref(),
        anthropic_completion_request(&state, &headers, request, live, pending_stream.as_ref()),
    )
    .await
    {
        Ok(response) => response,
        Err(error) => generation_error_to_response(error),
    }
}

async fn anthropic_completion_request(
    state: &AppState,
    headers: &HeaderMap,
    request: AnthropicRequest,
    live: std::sync::Arc<crate::server::LiveSettings>,
    pending_stream: Option<&PendingStream<'_>>,
) -> Response {
    let (mut translated, conversation_groups) = anthropic_request_to_chat_with_groups(&request);

    // Refuse media parts the loaded checkpoint cannot consume, with b10621's
    // own `<kind> input is not supported` wording, before any referenced URL or
    // file is read (issue #1451). Rendered in the Anthropic error envelope this
    // route uses, so a client parsing it does not have to special-case one
    // rejection.
    if let Some(rejection) = anthropic_media_rejection(&translated, state) {
        return media_rejection_response(rejection).into_response();
    }

    // Reject requests with no effective input before any model dispatch
    // (issue #805, extending the #773 guard to the Anthropic Messages
    // route). Runs on the translated `ChatCompletionRequest` so a non-empty
    // top-level `system` prompt (folded into a leading system message by
    // `anthropic_request_to_chat`) counts toward "effective input" the same
    // way `instructions`-alone does on the responses route.
    if !request_has_effective_input(&translated.chat_request) {
        return AnthropicErrorResponse::bad_request(
            "Request must include at least one non-empty message content or media input.",
        )
        .into_response();
    }

    // Enforce the chat route's tool rules: the tools array size limit (DoS via
    // template rendering) and the translated `tool_choice` (#1319, where
    // `{"type": "any"}` lands as `required` and `{"type": "tool"}` as a named
    // function). The check runs on the *converted* function tools (server
    // tools without `input_schema` are already dropped) since that is what
    // reaches the chat template.
    if let Err(message) = validate_chat_tool_inputs(&translated.chat_request) {
        return AnthropicErrorResponse::bad_request(message).into_response();
    }

    // Forced tool choice on a grammar-capable template (#1319): build the
    // constraint on the blocking pool before any generation work, in this
    // route's own error envelope.
    let structured = match build_chat_constraint(state, &translated.chat_request).await {
        Ok(structured) => structured,
        Err(err) => {
            return AnthropicErrorResponse::new(
                err.status,
                err.error.message,
                if err.status.is_client_error() {
                    "invalid_request_error"
                } else {
                    "api_error"
                },
            )
            .into_response();
        }
    };

    // Resolve the thinking budget exactly as the chat / responses routes do.
    let effective_max_tokens = resolve_server_max_tokens_with_live(
        &state.config,
        &live,
        translated.chat_request.params.max_tokens,
    );
    let raw_budget = pick_budget_alias(
        translated.chat_request.params.thinking_budget_tokens,
        translated.chat_request.params.thinking_token_budget,
        translated.chat_request.params.thinking_budget,
    );
    let mut budget_override =
        match resolve_request_budget(raw_budget, live.reasoning_budget, effective_max_tokens) {
            Ok(effective) => ReasoningBudgetOverride::Explicit(effective),
            Err(err) => {
                return AnthropicErrorResponse::bad_request(err.to_string()).into_response();
            }
        };

    let (mut prepared, mut compacted_output_cap) =
        match super::chat_compaction::prepare_chat_compaction(
            state,
            &live,
            &mut translated.chat_request,
            &mut budget_override,
            Some(&conversation_groups),
        )
        .await
        {
            Ok(result) => result,
            Err(error) => return compaction_error_response(error),
        };

    let include_thinking = thinking_enabled(&request);
    let priority = parse_priority_header(headers);
    let mut retried_media = false;
    loop {
        let check = prepared.expanded_prompt_check.clone();
        let response = if request.stream {
            stream_messages(
                state.clone(),
                live.clone(),
                &request,
                &translated,
                priority,
                budget_override,
                structured.clone(),
                include_thinking,
                compacted_output_cap,
                prepared,
                pending_stream,
            )
            .await
        } else {
            non_stream_messages(
                state.clone(),
                live.clone(),
                &request,
                &translated,
                priority,
                budget_override,
                structured.clone(),
                include_thinking,
                compacted_output_cap,
                prepared,
            )
            .await
        };
        if retried_media || pending_stream.is_some_and(PendingStream::is_cancelled) {
            return response;
        }
        let Some((check, before)) =
            check.and_then(|check| check.compaction_tokens().map(|tokens| (check, tokens)))
        else {
            return response;
        };
        retried_media = true;
        match super::chat_compaction::compact_media_overflow(
            state,
            &live,
            &mut translated.chat_request,
            &mut budget_override,
            Some(&conversation_groups),
            &check,
            before,
        )
        .await
        {
            Ok(result) => (prepared, compacted_output_cap) = result,
            Err(error) => return compaction_error_response(error),
        }
    }
}

fn compaction_error_response(err: crate::server::types::ErrorResponse) -> Response {
    let error_type = match err.status {
        StatusCode::SERVICE_UNAVAILABLE if err.error.error_type == "server_busy" => {
            "overloaded_error"
        }
        status if status.is_client_error() => "invalid_request_error",
        _ => "api_error",
    };
    AnthropicErrorResponse::new(err.status, err.error.message, error_type).into_response()
}

/// The scheduler stopped the sequence at the per-slot context bound rather
/// than at the token budget, which Anthropic reports as
/// `model_context_window_exceeded` even when the route did not clamp (a body
/// with media, or a prompt the local count underestimated).
fn stopped_at_context_window(stop_kind: &crate::server::model_provider::StopKind) -> bool {
    matches!(
        stop_kind,
        crate::server::model_provider::StopKind::ContextExhausted
    )
}

/// Leave an exhausted window to scheduler admission for the normal context-size error.
fn clamp_anthropic_max_tokens(
    max_tokens: &mut usize,
    window: Option<usize>,
    context_shift: bool,
    carries_media: bool,
    prompt_tokens: impl FnOnce() -> Option<usize>,
) -> bool {
    if context_shift || carries_media {
        return false;
    }
    let Some(window) = window else { return false };
    let Some(prompt_tokens) = prompt_tokens() else {
        return false;
    };
    let room = window.saturating_sub(prompt_tokens);
    if room == 0 || room >= *max_tokens {
        return false;
    }
    *max_tokens = room;
    true
}

async fn non_stream_messages(
    state: AppState,
    live: std::sync::Arc<crate::server::LiveSettings>,
    request: &AnthropicRequest,
    translated: &AnthropicTranslated,
    priority: crate::server::batch::RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<SharedConstraint>,
    include_thinking: bool,
    compacted_output_cap: Option<bool>,
    mut prepared: PreparedChatRequest,
) -> Response {
    let model_id = state.display_model_id().to_string();
    let echo_scope =
        crate::server::reasoning_echo::chat_scope(&state, &live, &translated.chat_request);

    // Loop-detection amplifier signal (issue #967): the Anthropic Messages
    // surface maps translated tool declarations into the chat request. The
    // declarations can turn the Gemma 4 family default-on on. The translator also
    // maps `tool_choice`, so an Anthropic `tool_choice: {"type": "none"}` lands as
    // `Mode("none")` and `effective_tools` drops the declarations here too.
    let amplified = chat_carries_loop_amplifier(&translated.chat_request);
    let primed_open_thinking =
        is_prompt_primed_open_thinking(&state.thinking_markers, &prepared.prompt);
    // A visible assistant prefill has started the content (#4082).
    let content_started = prepared.continues_content();
    let mut options = build_generate_options_with_live(
        &translated.chat_request.params,
        &state.config,
        &live,
        amplified,
    );
    let limited_by_context = compacted_output_cap.unwrap_or_else(|| {
        clamp_anthropic_max_tokens(
            &mut options.max_tokens,
            state.config.max_kv_size,
            state.config.context_shift,
            prepared.carries_media(),
            || {
                super::prompt_inspection::count_text_prompt_tokens(
                    &state,
                    &prepared.prompt,
                    prepared.prompt_token_ids.as_deref(),
                )
                .ok()
            },
        )
    });
    options.priority = priority;
    // per-request Gemma 4 image soft-token budget, resolved and validated from
    // the translated `image_url` content parts. `None` when unset.
    prepared.install_media_options(&mut options);
    crate::server::model_provider::AdmissionNotification::install_expanded_check(
        &mut options,
        prepared.expanded_prompt_check.take(),
    );
    // The model-side reasoning effort (#3435); `None` unless the model steers.
    options.model_reasoning_effort = prepared.model_reasoning_effort.clone();
    // A native chat renderer (Kimi K3's XTML format, #1338) produced the
    // prompt as token ids. Handing them to the provider is what keeps the
    // rendered structure intact: re-tokenizing `prepared.prompt` would have to
    // re-recognize control-token spellings, which is the injection surface the
    // native renderer closes. `None` for every template-rendered request.
    options.pre_rendered_prompt_tokens = prepared.prompt_token_ids.take();
    options.reasoning_budget = budget_override;
    // The prompt may already leave generation inside an open thinking block
    // (a template that primes `<think>\n`, #2123): the scheduler's
    // `ThinkingState` then counts reasoning from the first token, as on
    // `/v1/chat/completions`.
    options.thinking_enter_block_on_start = primed_open_thinking;
    options.thinking_primed_close =
        super::chat::primed_open_thinking_close_marker(&state.thinking_markers, &prepared.prompt);
    // Forced tool-call grammar (#1319), built at the request boundary.
    options.structured = structured;
    // Wire the cross-request prompt-prefix KV cache (epic #116) into the
    // Anthropic Messages path, mirroring the chat-completions handler. Built
    // after `prepare_chat_request_with_cache` so the digest sees the resolved
    // multimodal bytes; text-only requests yield an empty digest and a key
    // byte-identical to the chat path.
    options.prompt_cache_ctx = build_prompt_cache_request_context(
        &state,
        &live,
        prepared
            .render_request
            .as_deref()
            .unwrap_or(&translated.chat_request),
        &prepared.image_data,
        &prepared.audio_data,
        prepared.boundary_renders(),
    );

    // Slot accounting (#1440): ties this request to a numbered slot for
    // GET /slots. Taken before `options` moves into the provider call.
    // Qwen4 controls for this request (#3796), decided by the rule the
    // streaming route uses, stop strings included (#4084).
    let think_controls = crate::server::qwen4_output_markers::stream_controls(
        crate::server::qwen4_output_markers::ThinkControls::for_state(&state).as_ref(),
        options.stop_sequences.as_deref(),
    );
    let slot = std::sync::Arc::new(state.slots.begin(
        &prepared.prompt,
        super::slots::slot_params_json(&options, false),
        Some(options.max_tokens as i64),
    ));
    let result = match super::nonstream_generation::generate_while_connected(
        &state,
        &live,
        &slot,
        super::nonstream_generation::GenerationInput {
            prompt: prepared.prompt,
            options,
            images: prepared.image_data,
            audio: prepared.audio_data,
            videos: prepared.videos,
            media: prepared.media,
        },
    )
    .await
    {
        Ok(r) => r,
        Err(e) => return generation_error_to_response(e),
    };
    slot.finish(
        result.prompt_tokens,
        result.cached_tokens,
        result.completion_tokens,
        &result.text,
    );

    state.metrics.record_request(
        result.prompt_tokens,
        result.completion_tokens,
        result.generation_time_ms,
    );

    // Parse tool calls and recover the visible/reasoning split using the
    // shared chat helpers.
    let parse_tools = tool_calls::should_parse_tool_calls(&translated.chat_request);
    let shaping = ShapingText::new(
        think_controls.as_ref(),
        &state.tokenizer,
        &result.generated_token_ids,
        &result.text,
        0,
        result.stop_kind.word().is_some(),
    );
    let truncated = parse_tools
        .then(|| tool_calls::inkling_output_at_limit(&shaping.text, &result.finish_reason))
        .flatten();
    let output = truncated.unwrap_or(&shaping.text);
    // One stream filter configuration for the parse and the split, built
    // from what the streaming route gives its filter (#4082). The replay
    // reads a Qwen4 reply's provenance from the parse scope, so the scope
    // covers a no-tools reply too.
    let reply_config = tool_calls::ReplyFilterConfig::new(
        translated
            .chat_request
            .tools
            .as_deref()
            .filter(|_| parse_tools),
        primed_open_thinking,
    )
    .with_answer_wrapper(tool_calls::answer_wrapper_enabled(&state.tokenizer))
    .with_content_started(content_started);
    let scope = shaping.parse_scope();
    // The parse walks the reply once and returns the filter's reasoning
    // with its content (#4085).
    let (mut parsed_tools, replayed, spans) = if parse_tools {
        let (mut parsed, replayed, spans) =
            tool_calls::parse_tool_reply_with_spans(output, &reply_config);
        if translated.chat_request.parallel_tool_calls == Some(false) {
            parsed.tool_calls.truncate(1);
        }
        (Some(parsed), Some(replayed), spans)
    } else {
        (None, None, None)
    };
    let (mut visible_text, mut reasoning_text) = super::responses::split_reply_reasoning_with(
        output,
        parsed_tools
            .as_ref()
            .zip(replayed)
            .map(|(parsed, replayed)| (parsed, replayed, spans.as_deref())),
        &reply_config,
        if think_controls.is_some() {
            super::responses::ReasoningSources::ReplayFirst
        } else {
            super::responses::ReasoningSources::ParsedFirst
        },
    );
    drop(scope);
    shaping.unmask_in_place(&mut visible_text);
    if let Some(reasoning) = &mut reasoning_text {
        shaping.unmask_in_place(reasoning);
    }
    if let Some(parsed) = &mut parsed_tools {
        shaping.unmask_parsed(parsed);
    }
    if let Some(parsed) = &parsed_tools
        && parsed.failed(&result.finish_reason)
    {
        return AnthropicErrorResponse::api_error(format!(
            "tool_call_parse_error: {}",
            parsed.errors[0]
        ))
        .into_response();
    }
    let parsed_tool_calls = parsed_tools
        .as_ref()
        .filter(|p| p.has_tool_calls())
        .map(|p| p.tool_calls.as_slice());

    // Anthropic stop sequences: the scheduler now truncates on a native stop
    // sequence and reports which one matched (issue #1466), so prefer its
    // answer. `apply_stop_sequences` stays as the fallback for a match that
    // only becomes visible after reasoning/tool splitting, and it can no longer
    // find a scheduler-truncated match because the string is gone from the text.
    // Skip both when tool calls were produced.
    let (final_text, stop_sequence) = if parsed_tool_calls.is_some() || truncated.is_some() {
        (visible_text, None)
    } else {
        let (text, matched) =
            apply_stop_sequences(&visible_text, request.stop_sequences.as_deref());
        let matched = matched.or_else(|| result.stop_kind.word().map(str::to_string));
        (text, matched)
    };

    // Remember the `thinking` block this reply carries for a follow-up that
    // echoes only its text block (#2118). Only a block the client actually
    // received is recorded: without extended thinking the reasoning never
    // leaves the server, so no client could have echoed it. A tool-calling
    // turn is echoed back with its `tool_use` blocks, which the store never
    // fills.
    if include_thinking && parsed_tool_calls.is_none() {
        crate::server::reasoning_echo::record_reply(
            &state,
            echo_scope.as_ref(),
            &translated.chat_request.messages,
            &final_text,
            reasoning_text.as_deref(),
        );
    }

    let content_blocks = build_content_blocks(
        &final_text,
        reasoning_text.as_deref(),
        parsed_tool_calls,
        include_thinking,
    );
    let stop_reason = anthropic_stop_reason(
        &result.finish_reason,
        parsed_tool_calls.is_some() && truncated.is_none(),
        stop_sequence.as_deref(),
        limited_by_context || stopped_at_context_window(&result.stop_kind),
    );

    let stop_sequence = stop_sequence.filter(|_| stop_reason == "stop_sequence");
    let response = AnthropicMessageResponse::new(
        format!("msg_{}", short_uuid()),
        content_blocks,
        model_id,
        Some(stop_reason),
        stop_sequence,
        AnthropicUsage {
            input_tokens: result.prompt_tokens,
            output_tokens: result.completion_tokens,
        },
    );

    Json(response).into_response()
}

async fn stream_messages(
    state: AppState,
    live: std::sync::Arc<crate::server::LiveSettings>,
    request: &AnthropicRequest,
    translated: &AnthropicTranslated,
    priority: crate::server::batch::RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<SharedConstraint>,
    include_thinking: bool,
    compacted_output_cap: Option<bool>,
    mut prepared: PreparedChatRequest,
    pending_stream: Option<&PendingStream<'_>>,
) -> Response {
    let model_id = state.display_model_id().to_string();
    let echo_scope =
        crate::server::reasoning_echo::chat_scope(&state, &live, &translated.chat_request);

    // `message_start.usage.input_tokens` (issue #2337). A text-only prompt
    // can be counted from the prepared generation prompt immediately. A
    // prompt with media is one placeholder per part until the worker expands
    // it, so its event waits for the worker's figure (see the task below) and
    // this local count is only the fallback for a backend that never reports
    // one. Falls back to 0 if tokenization fails.
    let local_prompt_tokens = super::prompt_inspection::count_text_prompt_tokens(
        &state,
        &prepared.prompt,
        prepared.prompt_token_ids.as_deref(),
    )
    .ok();
    let defer_message_start = prepared.carries_media();

    // Loop-detection amplifier signal (issue #967): the Anthropic Messages
    // surface maps translated tool declarations into the chat request. The
    // declarations can turn the Gemma 4 family default-on on. The translator also
    // maps `tool_choice`, so an Anthropic `tool_choice: {"type": "none"}` lands as
    // `Mode("none")` and `effective_tools` drops the declarations here too.
    let amplified = chat_carries_loop_amplifier(&translated.chat_request);
    let primed_open_thinking =
        is_prompt_primed_open_thinking(&state.thinking_markers, &prepared.prompt);
    // A visible assistant prefill has started the content (#4082).
    let content_started = prepared.continues_content();
    let mut options = build_generate_options_with_live(
        &translated.chat_request.params,
        &state.config,
        &live,
        amplified,
    );
    let limited_by_context = compacted_output_cap.unwrap_or_else(|| {
        clamp_anthropic_max_tokens(
            &mut options.max_tokens,
            state.config.max_kv_size,
            state.config.context_shift,
            defer_message_start,
            || local_prompt_tokens,
        )
    });
    let local_prompt_tokens = local_prompt_tokens.unwrap_or(0);
    options.priority = priority;
    // per-request Gemma 4 image soft-token budget, resolved and validated from
    // the translated `image_url` content parts. `None` when unset.
    prepared.install_media_options(&mut options);
    crate::server::model_provider::AdmissionNotification::install_expanded_check(
        &mut options,
        prepared.expanded_prompt_check.take(),
    );
    // The model-side reasoning effort (#3435); `None` unless the model steers.
    options.model_reasoning_effort = prepared.model_reasoning_effort.clone();
    // A native chat renderer (Kimi K3's XTML format, #1338) produced the
    // prompt as token ids. Handing them to the provider is what keeps the
    // rendered structure intact: re-tokenizing `prepared.prompt` would have to
    // re-recognize control-token spellings, which is the injection surface the
    // native renderer closes. `None` for every template-rendered request.
    options.pre_rendered_prompt_tokens = prepared.prompt_token_ids.take();
    options.reasoning_budget = budget_override;
    // The prompt may already leave generation inside an open thinking block
    // (a template that primes `<think>\n`, #2123): the scheduler's
    // `ThinkingState` then counts reasoning from the first token, as on
    // `/v1/chat/completions`.
    options.thinking_enter_block_on_start = primed_open_thinking;
    options.thinking_primed_close =
        super::chat::primed_open_thinking_close_marker(&state.thinking_markers, &prepared.prompt);
    // Forced tool-call grammar (#1319), built at the request boundary.
    options.structured = structured;
    // Wire the prompt-prefix KV cache (epic #116) into the streaming Anthropic
    // path too, before `options`/`prepared` move into the spawned task.
    options.prompt_cache_ctx = build_prompt_cache_request_context(
        &state,
        &live,
        prepared
            .render_request
            .as_deref()
            .unwrap_or(&translated.chat_request),
        &prepared.image_data,
        &prepared.audio_data,
        prepared.boundary_renders(),
    );

    let queue_reservation = match state.model_provider.reserve_single_stream_queue_slot() {
        Ok(reservation) => reservation,
        Err(err) => return generation_error_to_response(err),
    };

    // b10621 resumable stream (#1444): tee the SSE frames into the
    // conversation's session when `X-Conversation-Id` was sent.
    let session = match pending_stream {
        Some(pending) => match pending.begin_attempt() {
            Some(session) => Some(session),
            None => {
                return generation_error_to_response(anyhow::anyhow!(
                    "stream request was superseded or cancelled"
                ));
            }
        },
        None => None,
    };
    let (sender, stream, cancelled, keepalive) =
        anthropic_sse_channel_resumable(128, state.config.sse_ping_interval, session);

    let model_id_for_task = model_id.clone();
    let stop_sequences = request.stop_sequences.clone();
    let parse_tools = tool_calls::should_parse_tool_calls(&translated.chat_request);
    let allow_parallel_calls = translated.chat_request.parallel_tool_calls != Some(false);
    let tools_for_parser = if parse_tools {
        translated.chat_request.tools.clone()
    } else {
        None
    };

    let admission =
        crate::server::model_provider::AdmissionWaiter::arm(&mut options, cancelled.clone());

    let echo_messages = (include_thinking && echo_scope.is_some())
        .then(|| translated.chat_request.messages.clone());

    tokio::task::spawn_blocking(move || {
        let message_id = format!("msg_{}", short_uuid());

        // message_start carries the prompt token count (matches upstream);
        // output_tokens accrues over the stream and is finalized in the
        // closing message_delta. A text-only prompt's count is known, so the
        // event goes out now. A prompt with media waits for the worker's
        // prefill report: on the batch scheduler every request that prefills
        // reports `PrefillStats` before its first token (the one-shot
        // first-token snapshot, plus a progress report per chunk of a chunked
        // prefill), and its `prompt_tokens` is the expanded length reported
        // in the generation usage. A backend that sends a token, a
        // completion or an error without that report gets the event first with
        // the best figure on hand: the local count before a token or an
        // error, the result's own count on completion.
        let message_start = AnthropicMessageStart::new(
            sender.clone(),
            AnthropicMessageResponse::new(
                message_id.clone(),
                vec![],
                model_id_for_task.clone(),
                None,
                None,
                AnthropicUsage {
                    input_tokens: local_prompt_tokens,
                    output_tokens: 0,
                },
            ),
        );
        if !defer_message_start {
            message_start.send(local_prompt_tokens);
        }

        // Shared streaming state.
        // Slot accounting (#1440); see the non-streaming arm above.
        let slot = state.slots.begin(
            &prepared.prompt,
            super::slots::slot_params_json(&options, true),
            Some(options.max_tokens as i64),
        );
        let controls = stream_controls(
            ThinkControls::for_state(&state).as_ref(),
            options.stop_sequences.as_deref(),
        );
        let mut raw_controls = Vec::new();
        let mut full_raw = String::new();
        // The configuration a non-streamed reply is replayed with (#4082):
        // primed state, `<answer>` wrapper (#2394), tools when calls are parsed.
        let mut stream_filter = crate::server::tool_calls::ReplyFilterConfig::new(
            tools_for_parser.as_deref(),
            primed_open_thinking,
        )
        .with_answer_wrapper(tool_calls::answer_wrapper_enabled(&state.tokenizer))
        .with_content_started(content_started)
        .stream_filter();
        let mut call_stream = tools_for_parser.as_deref().map(|tools| {
            AnthropicToolStream::new(tools, primed_open_thinking, allow_parallel_calls)
        });
        let mut emitter = AnthropicBlockEmitter::new();
        let mut visible_acc = String::new();
        let record_thinking = echo_messages.is_some();
        let mut thinking_acc = String::new();

        let result = state
            .model_provider
            .generate_streaming_with_meta_reserved_live(
                prepared.prompt,
                options,
                prepared.image_data,
                prepared.audio_data,
                prepared.videos,
                prepared.media,
                queue_reservation,
                cancelled,
                &live,
                |token, meta, lp| {
                    if token.is_empty() && lp.is_none() {
                        return;
                    }
                    message_start.send(local_prompt_tokens);
                    slot.on_token(&token);
                    if call_stream.is_some() {
                        if let Some(range) = controls
                            .as_ref()
                            .and_then(|c| c.marker_range(&token, meta.token_id, full_raw.len()))
                        {
                            crate::server::qwen4_output_markers::append_structural_range(
                                &mut raw_controls,
                                range,
                            );
                        }
                        full_raw.push_str(&token);
                    }
                    // Keep content and reasoning messages ordered when one decoded
                    // fragment contains more than one Inkling message.
                    let mut parts = token.split_inclusive("<|end_message|>").peekable();
                    while let Some(part) = parts.next() {
                        let emit = if parts.peek().is_some()
                            && controls.is_some()
                            && meta.token_id.is_some()
                        {
                            stream_filter.feed_literal(part)
                        } else {
                            feed_with_provenance(
                                controls.as_ref(),
                                &mut stream_filter,
                                part,
                                meta.token_id,
                            )
                        };
                        if include_thinking
                            && let Some(reasoning) = emit.reasoning.filter(|s| !s.is_empty())
                        {
                            if record_thinking {
                                thinking_acc.push_str(&reasoning);
                            }
                            emitter.open_thinking(&sender);
                            emitter.emit_thinking_delta(&sender, reasoning);
                        }
                        if let Some(text) = emit.content.filter(|s| !s.is_empty()) {
                            visible_acc.push_str(&text);
                            emitter.open_text(&sender);
                            emitter.emit_text_delta(&sender, text);
                        }
                    }
                    if let Some(streamer) = &mut call_stream {
                        streamer.feed(&token, controls.as_ref(), meta.token_id);
                    }
                },
                |stats| {
                    message_start.send(stats.prompt_tokens);
                    slot.on_prefill_progress(
                        stats.prompt_tokens,
                        stats.cached_tokens,
                        stats.processed,
                    );
                },
            );
        // From here a client disconnect is not a cancel.
        sender.generation_finished(result.as_ref().is_ok_and(|r| r.ran_to_end));
        message_start.send(match &result {
            Ok(r) => r.prompt_tokens,
            Err(_) => local_prompt_tokens,
        });

        // Flush any buffered content out of the stream filter.
        let trailing = stream_filter.flush();
        if include_thinking && let Some(reasoning) = trailing.reasoning.filter(|s| !s.is_empty()) {
            if record_thinking {
                thinking_acc.push_str(&reasoning);
            }
            emitter.open_thinking(&sender);
            emitter.emit_thinking_delta(&sender, reasoning);
        }
        if let Some(text) = trailing.content.filter(|s| !s.is_empty()) {
            visible_acc.push_str(&text);
            emitter.open_text(&sender);
            emitter.emit_text_delta(&sender, text);
        }

        if let Ok(r) = &result {
            slot.finish(
                r.prompt_tokens,
                r.cached_tokens,
                r.completion_tokens,
                &r.text,
            );
        }
        let result = match result {
            Ok(r) => r,
            Err(err) => {
                let queue_full = err.downcast_ref::<QueueFullError>().is_some();
                emitter.close_open_block(&sender);
                let _ = sender.send_event(&AnthropicStreamEvent::Error {
                    error: AnthropicStreamError {
                        error_type: if queue_full {
                            "overloaded_error".to_string()
                        } else if is_client_generation_error(&err) {
                            "invalid_request_error".to_string()
                        } else {
                            "api_error".to_string()
                        },
                        message: if queue_full {
                            "All slots are busy. Please try again later.".to_string()
                        } else {
                            err.to_string()
                        },
                    },
                });
                return;
            }
        };

        state.metrics.record_request(
            result.prompt_tokens,
            result.completion_tokens,
            result.generation_time_ms,
        );

        // An unclosed invoke at the generation limit is not a completed
        // call, even when its JSON body happened to be complete.
        let outcome = call_stream.map_or(Ok((false, false)), |streamer| {
            let shaping =
                ShapingText::from_control_ranges(controls.as_ref(), &full_raw, &raw_controls);
            streamer.finish(
                &shaping,
                &result.finish_reason,
                &message_id,
                &sender,
                &mut emitter,
            )
        });
        emitter.close_open_block(&sender);

        let (has_tool_calls, truncated) = match outcome {
            Ok(outcome) => outcome,
            Err(detail) => {
                let _ = sender.send_event(&AnthropicStreamEvent::Error {
                    error: AnthropicStreamError {
                        error_type: "api_error".to_string(),
                        message: format!("tool_call_parse_error: {detail}"),
                    },
                });
                return;
            }
        };

        // Stop-sequence detection on the visible text (skip when tool calls
        // were produced, mirroring upstream). The scheduler's own match wins
        // when it fired, because it truncated the streamed text and the string
        // is no longer present to be found here (issue #1466).
        let stop_sequence = if has_tool_calls || truncated {
            None
        } else {
            apply_stop_sequences(&visible_acc, stop_sequences.as_deref())
                .1
                .or_else(|| result.stop_kind.word().map(str::to_string))
        };

        let stop_reason = anthropic_stop_reason(
            &result.finish_reason,
            has_tool_calls && !truncated,
            stop_sequence.as_deref(),
            limited_by_context || stopped_at_context_window(&result.stop_kind),
        );

        let stop_sequence = stop_sequence.filter(|_| stop_reason == "stop_sequence");

        // Remember the streamed `thinking` block for a follow-up that echoes
        // only the text block (#2118), from exactly the deltas the client
        // received; see the non-streaming arm for what is skipped.
        if record_thinking && !has_tool_calls {
            crate::server::reasoning_echo::record_reply(
                &state,
                echo_scope.as_ref(),
                echo_messages.as_deref().unwrap_or_default(),
                &visible_acc,
                Some(&thinking_acc),
            );
        }

        let _ = sender.send_event(&AnthropicStreamEvent::MessageDelta {
            delta: AnthropicMessageDeltaBody {
                stop_reason: Some(stop_reason),
                stop_sequence,
            },
            usage: AnthropicMessageDeltaUsage {
                output_tokens: result.completion_tokens,
            },
        });
        let _ = sender.send_event(&AnthropicStreamEvent::MessageStop);
    });

    if let Err(error) = admission.wait().await {
        if let Some(pending) = pending_stream {
            pending.discard_attempt();
        }
        return generation_error_to_response(error);
    }

    if pending_stream.is_some_and(|pending| !pending.install()) {
        return generation_error_to_response(anyhow::anyhow!(
            "stream request was superseded or cancelled"
        ));
    }

    sse_response(stream, keepalive)
}

/// POST /v1/messages/count_tokens
///
/// Counts prompt tokens for the submitted history. When `/v1/messages` compacts
/// that history, its `usage.input_tokens` counts the final generation prompt.
pub async fn anthropic_count_tokens(
    State(state): State<AppState>,
    request: Result<Json<AnthropicRequest>, JsonRejection>,
) -> Response {
    let request = match parse_anthropic_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    if let Some(response) = chat_unavailable_response(&state) {
        return response;
    }
    let live = state.live();
    let translated = anthropic_request_to_chat(&request);

    // Refuse media parts the loaded checkpoint cannot consume before the render
    // below runs, because rendering is what resolves them: without this gate an
    // `image` block with a `url` source is downloaded and counted on a
    // checkpoint with no image tower, and this route never reaches a worker
    // that would refuse it later (issue #1748). Same check, same order and same
    // envelope as `anthropic_messages`, so both routes answer one body alike.
    if let Some(rejection) = anthropic_media_rejection(&translated, &state) {
        return media_rejection_response(rejection).into_response();
    }

    // Enforce the tools array size limit before rendering the chat template.
    // count_tokens expands `tools` into the template just like the main
    // endpoint, so it needs the same MAX_TOOLS guard to avoid a
    // template-rendering DoS (the main `anthropic_messages` handler applies
    // the identical check).
    if let Some(ref tools) = translated.chat_request.tools
        && tools.len() > MAX_TOOLS
    {
        return AnthropicErrorResponse::bad_request(format!(
            "Too many tools: {}. Maximum allowed is {MAX_TOOLS}.",
            tools.len()
        ))
        .into_response();
    }

    // Render and count through the helpers the other counting routes share
    // (issue #1788), so this route cannot drift from them or from the usage
    // `/v1/messages` reports: a body with images is counted on the worker,
    // after its soft-token expansion, rather than from the placeholder text.
    let prepared = match super::prompt_inspection::render_admitted_chat_prompt(
        &state,
        &live,
        translated.chat_request,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            let error_type = if err.status.is_client_error() {
                "invalid_request_error"
            } else {
                "api_error"
            };
            return AnthropicErrorResponse::new(err.status, err.error.message, error_type)
                .into_response();
        }
    };
    let token_count = match super::prompt_inspection::count_prompt_tokens(&state, &live, prepared)
        .await
    {
        Ok(count) => count,
        Err(super::prompt_inspection::PromptCountError::Tokenization(message)) => {
            return AnthropicErrorResponse::bad_request(format!("Tokenization error: {message}"))
                .into_response();
        }
        Err(super::prompt_inspection::PromptCountError::Worker(err)) => {
            return generation_error_to_response(err);
        }
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({ "input_tokens": token_count })),
    )
        .into_response()
}

/// Split the raw generation output into `(visible_text, reasoning?)`.
///
/// Mirrors the chat/responses split: when tool parsing ran, the parser's
/// `content` is the visible text; otherwise structural tokens are stripped
/// with the request's primed state. Reasoning is the parser's own (Harmony),
/// else the stream filter replay the chat route uses, configured with the
/// request's primed state and `tools` as the streaming filter is, so a
/// thinking marker inside a call is call text on both paths (#4067). A
/// reply that holds no call falls back to the text before a primed close.
#[cfg(test)]
pub(crate) fn split_tool_visible_reasoning(
    raw: &str,
    parsed: Option<&tool_calls::ToolCallParseResult>,
    primed_open_thinking: bool,
    tools: Option<&[crate::server::types::request::Tool]>,
) -> (String, Option<String>) {
    super::responses::split_reply_reasoning(
        raw,
        parsed,
        primed_open_thinking,
        tools,
        super::responses::ReasoningSources::ParsedFirst,
    )
}

/// [`split_tool_visible_reasoning`] for a reply whose prompt state and tools
/// a test does not set.
#[cfg(test)]
pub(crate) fn split_visible_reasoning(
    raw: &str,
    parsed: Option<&tool_calls::ToolCallParseResult>,
) -> (String, Option<String>) {
    split_tool_visible_reasoning(raw, parsed, false, None)
}

/// The raw reasoning fallback with a close counted wherever it is.
#[cfg(test)]
fn extract_reasoning_from_raw(raw: &str) -> Option<String> {
    super::responses::extract_reasoning_from_raw(raw, true, None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_no_think_returns_cleaned() {
        let (visible, reasoning) = split_visible_reasoning("hello world", None);
        assert_eq!(visible, "hello world");
        assert_eq!(reasoning, None);
    }

    #[test]
    fn split_inline_think_block() {
        let (visible, reasoning) = split_visible_reasoning("<think>reasoning</think>answer", None);
        assert_eq!(visible, "answer");
        assert_eq!(reasoning.as_deref(), Some("reasoning"));
    }

    #[test]
    fn split_open_primed_close_only() {
        let (visible, reasoning) = split_visible_reasoning("trace text</think>final", None);
        assert_eq!(visible, "final");
        assert_eq!(reasoning.as_deref(), Some("trace text"));
    }

    #[test]
    fn extract_reasoning_empty_yields_none() {
        assert_eq!(extract_reasoning_from_raw("</think>x"), None);
        assert_eq!(extract_reasoning_from_raw("<think></think>x"), None);
    }

    #[test]
    fn split_harmony_routes_analysis_to_reasoning() {
        // Harmony (GPT-OSS) carries reasoning in the parse result rather than an
        // inline `<think>` block. The split must surface `reasoning_content` as
        // the reasoning and keep the visible answer empty (the tool call becomes
        // a separate `tool_use` block), so `<think>`-only extraction is not
        // enough here.
        let parsed = tool_calls::ToolCallParseResult {
            format: Some(tool_calls::ToolCallFormat::Harmony),
            tool_calls: Vec::new(),
            content: String::new(),
            reasoning_content: Some("analysis scratchpad".to_string()),
            errors: Vec::new(),
        };
        let (visible, reasoning) =
            split_visible_reasoning("<|channel|>analysis<|message|>x", Some(&parsed));
        assert_eq!(visible, "");
        assert_eq!(reasoning.as_deref(), Some("analysis scratchpad"));
    }

    #[test]
    fn anthropic_clamps_only_to_positive_remaining_text_context() {
        for (window, prompt, shift, media, expected) in [
            (Some(4096), 100, false, false, 128),
            (Some(4096), 3968, false, false, 128),
            (Some(4096), 4000, false, false, 96),
            (Some(4096), 4000, true, false, 128),
            (Some(4096), 4000, false, true, 128),
            (Some(4096), 4096, false, false, 128),
            (Some(4096), 4100, false, false, 128),
            (None, 4000, false, false, 128),
        ] {
            let mut max_tokens = 128;
            let limited =
                clamp_anthropic_max_tokens(&mut max_tokens, window, shift, media, || Some(prompt));
            assert_eq!(max_tokens, expected);
            assert_eq!(limited, expected < 128);
        }
    }

    // -- no-effective-input rejection (issue #805), exercised on the
    // translated request `anthropic_messages` actually checks, mirroring the
    // matrix in `super::responses::tests` (issue #773 / #803).

    fn parse_req(body: &str) -> AnthropicRequest {
        serde_json::from_str(body).unwrap()
    }

    fn translate(body: &str) -> crate::server::types::request::ChatCompletionRequest {
        anthropic_request_to_chat(&parse_req(body)).chat_request
    }

    #[test]
    fn anthropic_route_rejects_empty_messages_array() {
        let chat_request = translate(r#"{"model":"m","max_tokens":8,"messages":[]}"#);
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_rejects_single_empty_string_content() {
        let chat_request =
            translate(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":""}]}"#);
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_rejects_whitespace_only_content() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"   \n\t"}]}"#,
        );
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_rejects_content_list_with_only_empty_text_block() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[
                {"role":"user","content":[{"type":"text","text":""}]}
            ]}"#,
        );
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_accepts_image_only_message() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[
                {"role":"user","content":[
                    {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}
                ]}
            ]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_accepts_tool_result_only_message() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
                {"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"}
            ]}]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_history_with_real_content_passes_despite_empty_last_message() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[
                {"role":"user","content":"What is the capital of France?"},
                {"role":"assistant","content":"Paris."},
                {"role":"user","content":""}
            ]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_system_prompt_alone_counts_as_effective_input() {
        // `system` is folded into a leading system message by
        // `anthropic_request_to_chat` (see `anthropic_translator.rs`), so a
        // request with an empty `messages` array but a real `system` prompt
        // is not degenerate, consistent with how `instructions`-alone is
        // treated on the responses route (issue #803).
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"system":"You are a helpful assistant.","messages":[]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_rejects_empty_system_and_empty_messages() {
        let chat_request =
            translate(r#"{"model":"m","max_tokens":8,"system":"   ","messages":[]}"#);
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn anthropic_route_accepts_normal_request() {
        let chat_request = translate(
            r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"Hello there"}]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    // -- media capability rejections in the Anthropic envelope (issue #1349).

    fn chat_request_with_media_parts(
        parts: serde_json::Value,
    ) -> crate::server::types::request::ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "gemma-4-12b-it-4bit",
            "messages": [{"role": "user", "content": parts}],
        }))
        .expect("the media-part fixture parses as a chat request")
    }

    #[test]
    fn combined_video_audio_refusal_renders_as_a_client_error_in_the_anthropic_envelope() {
        // A checkpoint that takes each modality alone but has no merge path for
        // the pair. `media_rejection_response` is exercised directly because
        // `AnthropicContentBlock` has no video or audio variant, so no
        // `/v1/messages` body can drive this arm end to end; the fixture is an
        // OpenAI-shaped request because that is the type the shared boundary
        // takes. What the test pins is the switch itself: a combination refusal
        // is a client error and must not be flattened into the per-modality
        // 501 the arm below returns.
        let each_alone = crate::server::state::ModelMediaSupport {
            image: true,
            audio: true,
            video_native: true,
            video_frames_fallback: false,
            video_with_audio: false,
            single_page_required: false,
            audio_refusal: None,
            image_refusal: None,
        };
        let request = chat_request_with_media_parts(serde_json::json!([
            {"type": "video_url", "video_url": {"url": "file:///clip.mp4"}},
            {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}},
        ]));
        let rejection =
            crate::server::media_capability_rejection(&request, each_alone, "gemma-4-12b-it-4bit")
                .expect("video plus audio is refused without a merge path");
        let rendered = media_rejection_response(rejection);

        assert_eq!(rendered.status, StatusCode::BAD_REQUEST);
        assert_eq!(rendered.error.error_type, "invalid_request_error");
        assert_eq!(
            rendered.error.message,
            "Combined video and audio inputs are not supported"
        );
    }

    #[test]
    fn per_modality_refusal_renders_as_a_capability_gap_in_the_anthropic_envelope() {
        // The other half of the same switch: a checkpoint with no audio tower
        // at all cannot be talked into serving audio by editing the request, so
        // it keeps the 501 `not_supported_error` shape issue #1451 gave it.
        let no_audio = crate::server::state::ModelMediaSupport {
            image: true,
            audio: false,
            video_native: true,
            video_frames_fallback: false,
            video_with_audio: false,
            single_page_required: false,
            audio_refusal: None,
            image_refusal: None,
        };
        let request = chat_request_with_media_parts(serde_json::json!([
            {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}},
        ]));
        let rejection =
            crate::server::media_capability_rejection(&request, no_audio, "gemma-4-12b-it-4bit")
                .expect("audio is refused by a checkpoint with no audio tower");
        let rendered = media_rejection_response(rejection);

        assert_eq!(rendered.status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(rendered.error.error_type, "not_supported_error");
        assert!(
            rendered
                .error
                .message
                .starts_with("audio input is not supported"),
            "{}",
            rendered.error.message
        );
    }
}

#[cfg(test)]
#[path = "anthropic_count_tokens_tests.rs"]
mod anthropic_count_tokens_tests;
