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

//! HTTP handlers for the OpenAI Responses API.
//!
//! Phase 1 endpoints:
//!
//! - `POST /v1/responses`        — create a response (sync, streaming, or
//!   `background: true`, see [`super::responses_background`])
//! - `GET /v1/responses/:id`     — retrieve a stored response
//! - `DELETE /v1/responses/:id`  — delete a stored response
//! - `POST /v1/responses/:id/cancel` — best-effort cancellation
//!
//! `POST /v1/responses/compact` lives in [`super::responses_compact`].
//!
//! The handlers are intentionally thin: every meaningful decision lives
//! in [`crate::server::responses_translator`] (request flattening +
//! outbound assembly) and in the existing chat-completions building
//! blocks (`prepare_chat_request_with_cache`, `build_generate_options`,
//! `tool_calls::*`, `structured::*`). The streamed generation itself, with
//! its envelope sequencing, lives in [`super::responses_run`], which drives
//! it into a [`super::responses_run::ResponseEventSink`].

use axum::{
    Json,
    extract::{Path, Query, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use crate::server::chat_request::{
    prepare_chat_request_with_cache_and_video_allowlist, request_has_effective_input,
};
use crate::server::config::ReasoningBudgetOverride;
use crate::server::conversation_store::ConversationItem;
use crate::server::responses_store::StoredResponse;
#[cfg(test)]
use crate::server::responses_translator::responses_request_to_chat;
use crate::server::responses_translator::{
    OutboundContext, ResponsesTranslateError, build_response_object,
    responses_request_to_chat_with_mcp,
};
use crate::server::streaming::sse_response;
use crate::server::streaming_responses::responses_sse_channel_resumable;
use crate::server::thinking_budget::{pick_budget_alias, resolve_request_budget};
use crate::server::tool_calls;
// The streamed generation moved to `responses_run` (#2896); these stay
// imported here for the inline test module's `use super::*`.
#[cfg(test)]
use crate::server::tool_calls::stream_filter::StreamFilter;
use crate::server::types::ErrorResponse;
use crate::server::types::responses_request::CreateResponseRequest;
use crate::server::types::responses_response::{ResponseErrorBody, ResponseObject, ResponseStatus};
#[cfg(test)]
use crate::server::types::responses_response::{ResponseOutputItem, ResponseReasoningPart};
use crate::server::{AppState, LiveSettings};

fn generation_error_to_response(err: anyhow::Error) -> ErrorResponse {
    super::generation_error_to_response(err)
}

use super::responses_auto_compact::{
    AutoCompaction, apply_auto_compaction, cap_output_tokens, clamp_reasoning_budget, final_status,
    mark_incomplete_output, parse_context_management, prepend_compaction_item, stopped_at_limit,
};

use super::responses_run::{
    ResponseEventSink, SseResponseSink, drive_response_run, prepare_response_run,
};

use super::chat::{
    build_generate_options_with_live, build_prompt_cache_request_context,
    is_prompt_primed_open_thinking, parse_priority_header, validate_top_n_sigma,
    validate_typical_p, validate_xtc_params,
};
use crate::server::request_options::{
    chat_carries_loop_amplifier, resolve_server_max_tokens_with_live,
};

/// A rejected call is a failed response only if there is no usable sibling
/// and generation ended naturally (rather than at its output limit).
pub(super) fn tool_parse_error(
    parsed: Option<&tool_calls::types::ToolCallParseResult>,
    finish_reason: &str,
) -> Option<ResponseErrorBody> {
    parsed
        .filter(|p| p.failed(finish_reason))
        .map(|p| ResponseErrorBody {
            error_type: Some("server_error"),
            code: "tool_call_parse_error".to_string(),
            message: p.errors[0].clone(),
        })
}

/// POST /v1/responses
pub async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Result<Json<CreateResponseRequest>, JsonRejection>,
) -> Response {
    let request = match super::parse_json_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    let live = state.live();
    if let Some(response) = super::chat_not_available(&state) {
        return response.into_response();
    }
    // `context_management` (issue #2397) is validated before any work.
    let compact_threshold = match parse_context_management(request.context_management.as_ref()) {
        Ok(threshold) => threshold,
        Err(err) => return err.into_response(),
    };
    // Codex `compaction_trigger` (issue #2523): a terminal trigger answers
    // with one compaction item and no generation, on either arm. It is
    // checked before the background and MCP setup, which a trigger never
    // uses (`prepare_mcp` may contact MCP servers), so the trigger never
    // reaches the translator either.
    if request.input.contains_compaction_trigger() {
        return super::responses_compact::compaction_trigger_response(state, request).await;
    }
    // Background mode (issue #2898): the create call answers `queued` and the
    // generation runs as a detached job. Everything validated below still
    // returns a synchronous 400; the slow steps move into the job.
    let background = request.background == Some(true);
    if background
        && let Err(err) = super::responses_background::validate_background_request(&state, &request)
    {
        return err.into_response();
    }

    // A disaggregated role node generates nothing here (#4263). Say so before
    // the MCP setup, which may contact servers, and before the tool loop, which
    // commits its SSE response ahead of the first model turn.
    if let Err(err) = state.model_provider.ensure_generates_over_http() {
        return super::generation_error_to_response(err).into_response();
    }

    // Server-side MCP tool loop (issue #1457): resolve the request's `mcp`
    // tools and approval answers first, so everything about them that is a
    // 400 is answered before any model or tool work. `None` when the request
    // has no MCP side, and always when the loop is disabled; the translator
    // below then refuses an `mcp` tool with the message naming the opt-in.
    let mcp_setup = match super::responses_mcp::prepare_mcp(&state, &request).await {
        Ok(setup) => setup,
        Err(err) => return err.into_response(),
    };
    if mcp_setup.is_some() && compact_threshold.is_some() {
        return ErrorResponse::new(
            "context_management is not supported together with mcp tools",
            "invalid_request_error",
        )
        .into_response();
    }

    // -- Translate Responses request → ChatCompletionRequest ---------------
    let mut translated = match responses_request_to_chat_with_mcp(
        &request,
        state.responses_store.as_ref(),
        state.conversation_store.as_ref(),
        state.mcp.is_some(),
    ) {
        Ok(t) => t,
        Err(err) => return translate_error_to_response(err).into_response(),
    };
    // The MCP tools the request may use are function tools to the model.
    if let Some(setup) = mcp_setup.as_ref() {
        setup.add_tools(&mut translated.chat_request);
    }

    // Refuse media parts the loaded checkpoint cannot consume, with b10621's
    // own `<kind> input is not supported` wording, before any referenced URL or
    // file is read (issue #1451).
    if let Some(rejection) = crate::server::media_capability_rejection(
        &translated.chat_request,
        state.media_support,
        state.display_model_id(),
    ) {
        return rejection.into_response();
    }

    // Substitute a clip with its sampled frames when the checkpoint has no
    // native video path (issue #1322), on the same seam the chat route uses:
    // after the capability gate, before any render. Both `create_response`
    // handlers below read `translated`, so rewriting once here covers the
    // streaming and non-streaming paths alike. A background job decodes
    // inside the job: the create call must not wait for it.
    if !background
        && let Err(err) = crate::server::chat_request::expand_request_video_parts(
            &state,
            &mut translated.chat_request,
        )
        .await
    {
        return err.into_error_response().into_response();
    }

    // Reject requests with no effective input before any model dispatch
    // (issue #773), mirroring the chat-completions check. Runs on the
    // translated `ChatCompletionRequest` so history pulled in from
    // `previous_response_id` / `conversation` and the `instructions`
    // system-message counts toward "effective input" the same way a
    // legitimate chat-completions history turn would.
    if !request_has_effective_input(&translated.chat_request) {
        return ErrorResponse::new(
            "Request must include at least one non-empty message content or media input.",
            "invalid_request_error",
        )
        .into_response();
    }

    // Validate XTC (Exclude Top Choices) sampling parameter ranges before any
    // generation work begins.
    if let Err(message) = validate_xtc_params(
        translated.chat_request.params.xtc_threshold,
        translated.chat_request.params.xtc_probability,
    ) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }
    if let Err(message) = validate_top_n_sigma(translated.chat_request.params.top_n_sigma) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }
    if let Err(message) = validate_typical_p(translated.chat_request.params.typical_p) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }

    // Reject invalid tool shapes with the chat route's own messages before any
    // template or grammar work (#1319): `tool_choice` is forwarded unchanged by
    // the translator, so the same rules apply here.
    if let Err(message) = super::chat::validate_chat_tool_inputs(&translated.chat_request) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }

    // Automatic compaction (issue #2397): count, and compact at the
    // threshold, once the request is known to be valid. A rebuilt request
    // repeats the video substitution its original went through above. It is
    // a full generation pass, so a background job runs it inside the job.
    let auto = match compact_threshold {
        Some(threshold) if !background => {
            match apply_auto_compaction(&state, &live, &request, &mut translated, threshold).await {
                Ok(auto) => Some(auto),
                Err(err) => return err.into_response(),
            }
        }
        _ => None,
    };
    if auto.as_ref().is_some_and(AutoCompaction::compacted)
        && let Err(err) = crate::server::chat_request::expand_request_video_parts(
            &state,
            &mut translated.chat_request,
        )
        .await
    {
        return err.into_error_response().into_response();
    }

    // Build the structured-output constraint up front: the `text.format`
    // json_schema, otherwise the forced tool-call grammar (#1319).
    let structured =
        match super::chat::build_chat_constraint(&state, &translated.chat_request).await {
            Ok(structured) => structured,
            Err(response) => return response.into_response(),
        };

    // Resolve thinking budget the same way the chat path does.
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
    let budget_override =
        match resolve_request_budget(raw_budget, live.reasoning_budget, effective_max_tokens) {
            Ok(effective) => ReasoningBudgetOverride::Explicit(effective),
            Err(err) => {
                return ErrorResponse::new(err.to_string(), "invalid_request_error")
                    .into_response();
            }
        };

    let priority = parse_priority_header(&headers);
    let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    let created_at = crate::server::clock::unix_seconds_now() as f64;

    if let Some(setup) = mcp_setup {
        return super::responses_mcp::create_mcp_response(
            super::responses_mcp::McpResponseArgs {
                state,
                live,
                request,
                translated,
                response_id,
                created_at,
                priority,
                budget_override,
                structured,
                setup,
            },
            &headers,
        )
        .await;
    }

    if background {
        return super::responses_background::create_background_response(
            super::responses_background::BackgroundJob {
                state,
                live,
                request,
                translated,
                response_id,
                created_at,
                priority,
                budget_override,
                structured,
                compact_threshold,
            },
        );
    }

    if request.stream {
        // b10621 resumable streams (#1444): `X-Conversation-Id` attaches a
        // replayable session, scoped to the presenting API key.
        let resumable = super::chat::ResumableStreamContext {
            conversation_id: super::stream::conversation_id_from_headers(&headers),
            owner: super::stream::request_stream_owner(&state, &headers),
        };
        stream_create_response(
            state,
            live,
            request,
            translated,
            response_id,
            created_at,
            priority,
            budget_override,
            structured,
            resumable,
            auto,
        )
        .await
    } else {
        non_stream_create_response(
            state,
            live,
            request,
            translated,
            response_id,
            created_at,
            priority,
            budget_override,
            structured,
            auto,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn non_stream_create_response(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: CreateResponseRequest,
    translated: crate::server::responses_translator::TranslatedRequest,
    response_id: String,
    created_at: f64,
    priority: crate::server::batch::RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
    auto: Option<AutoCompaction>,
) -> Response {
    if !state.can_accept_request() {
        return ErrorResponse::service_unavailable("All slots are busy. Please try again later.")
            .into_response();
    }

    let model_id = state.display_model_id().to_string();
    let prompt_cache_enabled = state.prompt_cache.is_some();
    // Reasoning re-injection for content-only history (#2110, #2118), as on
    // `/v1/chat/completions`: only the render sees the filled copy; the cache
    // context, tool parsing and the record read the translated request as the
    // client sent it. A `reasoning` input item maps to `Message.reasoning`, so
    // client-sent reasoning still wins.
    let echo_scope =
        crate::server::reasoning_echo::chat_scope(&state, &live, &translated.chat_request);
    let render_request = crate::server::reasoning_echo::render_request(
        &state,
        echo_scope.as_ref(),
        &translated.chat_request,
    );
    let prepared = prepare_chat_request_with_cache_and_video_allowlist(
        &state.chat_template,
        &render_request,
        live.chat_template_kwargs.as_ref(),
        prompt_cache_enabled,
        state.history_boundary_render(),
        state.prefill_assistant(),
        &state.thinking_markers,
        &state.video_dir_allowlist,
    )
    .await;
    let mut prepared = match prepared {
        Ok(prepared) => prepared,
        Err(err) => {
            return ErrorResponse::new(err.to_string(), "invalid_request_error").into_response();
        }
    };
    // Loop-detection amplifier signal (issues #967 and #977): the Responses
    // translator maps the tool fields onto the chat request. Structured output
    // alone no longer arms the family default.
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
    // Output cap at the remaining context, for `context_management`
    // requests only (issue #2397, mlx-vlm#2458).
    if let Some(auto) = auto.as_ref()
        && let Err(err) = cap_output_tokens(&state, auto, &prepared, &mut options.max_tokens)
    {
        return err.into_response();
    }
    options.priority = priority;
    // per-request Gemma 4 image soft-token budget, resolved and validated from
    // the translated `image_url` content parts. `None` when unset.
    prepared.install_media_options(&mut options);
    // The model-side reasoning effort (#3435); `None` unless the model steers.
    options.model_reasoning_effort = prepared.model_reasoning_effort.clone();
    // A native chat renderer (Kimi K3's XTML format, #1338) produced the
    // prompt as token ids. Handing them to the provider is what keeps the
    // rendered structure intact: re-tokenizing `prepared.prompt` would have to
    // re-recognize control-token spellings, which is the injection surface the
    // native renderer closes. `None` for every template-rendered request.
    options.pre_rendered_prompt_tokens = prepared.prompt_token_ids.take();
    options.reasoning_budget = budget_override;
    // The budget was validated against the uncapped limit; keep it below the
    // capped one (issue #2397).
    if auto.is_some() {
        clamp_reasoning_budget(&mut options.reasoning_budget, options.max_tokens);
    }
    // The prompt may already leave generation inside an open thinking block
    // (a template that primes `<think>\n`, #2123): the scheduler's
    // `ThinkingState` then counts reasoning from the first token, as on
    // `/v1/chat/completions`.
    options.thinking_enter_block_on_start = primed_open_thinking;
    options.thinking_primed_close =
        super::chat::primed_open_thinking_close_marker(&state.thinking_markers, &prepared.prompt);
    options.structured = structured;
    // Wire the cross-request prompt-prefix KV cache (epic #116) into the
    // Responses path, mirroring the chat-completions handler. Built after
    // `prepare_chat_request_with_cache` so the digest sees the resolved
    // multimodal bytes; text-only requests yield a key byte-identical to the
    // chat path.
    options.prompt_cache_ctx = build_prompt_cache_request_context(
        &state,
        &live,
        &translated.chat_request,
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
    let slot = state.slots.begin(
        &prepared.prompt,
        super::slots::slot_params_json(&options, false),
        Some(options.max_tokens as i64),
    );
    let result = state
        .model_provider
        .generate_with_media_and_videos_declared_live_with_prefill(
            prepared.prompt,
            options,
            prepared.image_data,
            prepared.audio_data,
            prepared.videos,
            prepared.media,
            &live,
            |stats| {
                slot.on_prefill_progress(stats.prompt_tokens, stats.cached_tokens, stats.processed);
            },
        );

    let result = match result {
        Ok(r) => r,
        Err(e) => return generation_error_to_response(e).into_response(),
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

    // Qwen4 (#3796): only control-produced thinking markers are structural;
    // the shaping below reads a masked reply and its outputs are unmasked.
    let shaping = crate::server::qwen4_output_markers::ShapingText::new(
        think_controls.as_ref(),
        &state.tokenizer,
        &result.generated_token_ids,
        &result.text,
        0,
        matches!(
            result.stop_kind,
            crate::server::model_provider::StopKind::Word(_)
        ),
    );
    // Parse tool calls (reuse chat-path helpers).
    let parse_tools = tool_calls::should_parse_tool_calls(&translated.chat_request);
    let complete_prefix = parse_tools
        .then(|| tool_calls::inkling_output_at_limit(&shaping.text, &result.finish_reason))
        .flatten();
    let parse_text = complete_prefix.unwrap_or(&shaping.text);
    let at_limit = stopped_at_limit(auto.as_ref(), &result.finish_reason, parse_tools);
    // One stream filter configuration for the parse and the split, built
    // from what the streaming route gives its filter (#4082): the request's
    // tools when it parses calls, the primed state, and GLM-4.1V-Thinking's
    // `<answer>` wrapper for a tokenizer that defines it (#2394). The replay
    // reads a Qwen4 reply's provenance from the parse scope, so the scope
    // covers a no-tools reply too.
    let (mut parsed_tools, mut visible_text, mut reasoning_text) = {
        let reply_config = tool_calls::ReplyFilterConfig::new(
            translated
                .chat_request
                .tools
                .as_deref()
                .filter(|_| parse_tools),
            primed_open_thinking,
        )
        .with_answer_wrapper(tool_calls::answer_wrapper_enabled(&state.tokenizer))
        .with_content_started(content_started)
        .with_specific_function(
            translated
                .chat_request
                .tool_choice
                .as_ref()
                .and_then(|choice| choice.specific_function()),
        );
        let _scope = shaping.parse_scope();
        // The parse walks the reply once and returns the filter's reasoning
        // with its content (#4085).
        let (parsed_tools, replayed, spans) = match parse_tools
            .then(|| tool_calls::parse_tool_reply_with_spans(parse_text, &reply_config))
        {
            Some((parsed, replayed, spans)) => (Some(parsed), Some(replayed), spans),
            None => (None, None, None),
        };
        let (visible_text, reasoning_text) = split_reply_reasoning_with(
            parse_text,
            parsed_tools
                .as_ref()
                .zip(replayed)
                .map(|(parsed, replayed)| (parsed, replayed, spans.as_deref())),
            &reply_config,
            ReasoningSources::ReplayFirst,
        );
        (parsed_tools, visible_text, reasoning_text)
    };
    shaping.unmask_in_place(&mut visible_text);
    if let Some(reasoning) = reasoning_text.as_mut() {
        shaping.unmask_in_place(reasoning);
    }
    if let Some(parsed) = parsed_tools.as_mut() {
        shaping.unmask_parsed(parsed);
    }
    let reasoning_tokens =
        count_reasoning_tokens_off_executor(&state.tokenizer, reasoning_text.as_deref()).await;
    // Remember the `reasoning` item this reply carries for a follow-up that
    // echoes only the message item (#2118). A tool-calling turn is echoed back
    // with its function calls, which the store never fills.
    let error = tool_parse_error(parsed_tools.as_ref(), &result.finish_reason);
    if error.is_none() && !parsed_tools.as_ref().is_some_and(|p| p.has_tool_calls()) {
        crate::server::reasoning_echo::record_reply(
            &state,
            echo_scope.as_ref(),
            &translated.chat_request.messages,
            &visible_text,
            reasoning_text.as_deref(),
        );
    }

    let completed_at = crate::server::clock::unix_seconds_now() as f64;
    let (status, incomplete_reason) = if error.is_some() {
        (ResponseStatus::Failed, None)
    } else {
        final_status(at_limit)
    };
    let mut response = build_response_object(OutboundContext {
        tool_names: Some(&translated.tool_names),
        timings: Some(crate::server::types::native_completion::response_timings(
            &result,
        )),
        response_id: response_id.clone(),
        model_id: model_id.clone(),
        created_at,
        completed_at,
        status,
        prompt_tokens: result.prompt_tokens,
        completion_tokens: result.completion_tokens,
        cached_tokens: result.cached_tokens,
        reasoning_tokens,
        text: visible_text,
        reasoning_text,
        parsed_tool_calls: parsed_tools.as_ref(),
        max_tool_calls: request.max_tool_calls,
        request: &request,
        error,
        incomplete_reason,
        finish_reason: result.finish_reason.clone(),
    });
    prepend_compaction_item(auto.as_ref(), &mut response);
    mark_incomplete_output(&mut response);

    persist_response(&state, &request, &translated, &response);

    Json(response).into_response()
}

#[allow(clippy::too_many_arguments)]
async fn stream_create_response(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: CreateResponseRequest,
    translated: crate::server::responses_translator::TranslatedRequest,
    response_id: String,
    created_at: f64,
    priority: crate::server::batch::RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
    resumable: super::chat::ResumableStreamContext,
    auto: Option<AutoCompaction>,
) -> Response {
    // The resumable session attaches only after the run is prepared, so a
    // request refused while preparing never replaces one.
    let mut run = match prepare_response_run(
        state.clone(),
        live,
        request,
        translated,
        response_id,
        created_at,
        priority,
        budget_override,
        structured,
        auto,
    )
    .await
    {
        Ok(run) => run,
        Err(err) => return err.into_response(),
    };

    // b10621 resumable stream (#1444): tee the SSE frames into the
    // conversation's session when `X-Conversation-Id` was sent.
    let session = resumable.conversation_id.as_deref().map(|cid| {
        state
            .stream_sessions
            .create_or_replace(cid, resumable.owner.clone())
    });
    let (sender, stream, cancelled, keepalive) =
        responses_sse_channel_resumable(128, state.config.sse_ping_interval, session);
    // Registers the response for `POST /v1/responses/:id/cancel`.
    let sink: std::sync::Arc<dyn ResponseEventSink> =
        std::sync::Arc::new(SseResponseSink::new(&run, sender, &cancelled));

    let admission = run.arm_admission(cancelled.clone());
    tokio::task::spawn_blocking(move || drive_response_run(run, cancelled, sink));

    if let Err(error) = admission.wait().await {
        return generation_error_to_response(error).into_response();
    }

    sse_response(stream, keepalive)
}

fn response_storage_disabled() -> Response {
    ErrorResponse::new(
            "response storage is disabled on this server; restart with --responses-store-max-entries > 0",
            "invalid_request_error",
        )
        .into_response()
}

/// GET /v1/responses/:id/input_items returns only the saved turn's inputs.
pub async fn response_input_items(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let Some(store) = state.responses_store.as_ref() else {
        return response_storage_disabled();
    };
    // A `store: true` background response is listable before it is stored,
    // like retrieve; a `store: false` one never is.
    let items = store
        .get(&id)
        .map(|stored| stored.input_items)
        .or_else(|| store.background_input_items(&id));
    let Some(items) = items else {
        return response_not_found(&id);
    };
    let Ok(serde_json::Value::Array(data)) = serde_json::to_value(&items) else {
        return ErrorResponse::internal_server_error("could not serialize response input items")
            .into_response();
    };
    let first_id = data.first().and_then(|item| item.get("id"));
    let last_id = data.last().and_then(|item| item.get("id"));
    Json(serde_json::json!({
        "object": "list",
        "first_id": first_id,
        "last_id": last_id,
        "has_more": false,
        "data": data,
    }))
    .into_response()
}

/// GET /v1/responses/:id
///
/// With `?stream=true` it replays and tails the events of a streamed
/// background response, from `starting_after` when given (issue #2900).
pub async fn retrieve_response(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(query): Query<super::responses_background_stream::RetrieveResponseQuery>,
) -> Response {
    let Some(store) = state.responses_store.as_ref() else {
        return response_storage_disabled();
    };
    if let Some(response) =
        super::responses_background_stream::resume_stream(&state, store, &id, &query)
    {
        return response;
    }
    // A background response is readable before it is stored (`queued`,
    // `in_progress`), and a `store: false` one only through its snapshot.
    let response = store
        .get(&id)
        .map(|stored| stored.response)
        .or_else(|| store.background_snapshot(&id));
    match response {
        Some(response) => Json(response).into_response(),
        None => response_not_found(&id),
    }
}

/// The 404 for a response id nothing knows: OpenAI's error envelope with
/// type `not_found`.
///
/// Used by: [`retrieve_response`], [`cancel_response`], and the router pool's
/// dispatcher when no loaded model owns the id (issue #2901).
pub(crate) fn response_not_found(id: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(ErrorResponse::new(
            format!("response '{id}' not found"),
            "not_found",
        )),
    )
        .into_response()
}

/// DELETE /v1/responses/:id
pub async fn delete_response(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let Some(store) = state.responses_store.as_ref() else {
        return ErrorResponse::new(
            "response storage is disabled on this server",
            "invalid_request_error",
        )
        .into_response();
    };
    // An active background job has no stored record to delete, and removing
    // it would leave its generation running unobserved.
    if let Some(status) = store.background_status(&id) {
        return ErrorResponse::new(
            format!(
                "response '{id}' has not finished (status: {}); cancel it with \
                 POST /v1/responses/{id}/cancel before deleting it",
                status.as_str()
            ),
            "invalid_request_error",
        )
        .into_response();
    }
    let deleted = store.remove(&id).is_some();
    Json(serde_json::json!({
        "id": id,
        "object": "response.deleted",
        "deleted": deleted,
    }))
    .into_response()
}

/// POST /v1/responses/:id/cancel
pub async fn cancel_response(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let Some(store) = state.responses_store.as_ref() else {
        return ErrorResponse::new(
            "response storage is disabled on this server",
            "invalid_request_error",
        )
        .into_response();
    };

    // A background response answers with its final object (issue #2899).
    // Checked first: an active job is in neither the stored entries nor,
    // for a moment before its terminal write, the in-flight registry.
    if let Some(reply) = super::responses_background::cancel_background_response(
        store,
        &id,
        super::responses_background::BACKGROUND_CANCEL_WAIT,
    )
    .await
    {
        return reply;
    }

    // Responses are persisted only after generation finishes. Check before
    // signalling a stream whose in-flight token may not yet be unregistered.
    if let Some(stored) = store.get(&id) {
        // Cancelling twice is idempotent in OpenAI's API: a repeat call
        // returns the final Response object.
        if stored.response.status == ResponseStatus::Cancelled {
            return Json(stored.response).into_response();
        }
        return ErrorResponse::new(
            format!("response '{id}' has already finished and cannot be cancelled"),
            "invalid_request_error",
        )
        .into_response();
    }

    if store.cancel_in_flight(&id) {
        // The streaming task is still mid-flight; return a minimal
        // "cancelled" envelope so the client knows the cancel call was
        // honoured. The persisted entry (when `store=true`) will be
        // written by the streaming task on its way out.
        return Json(serde_json::json!({
            "id": id,
            "object": "response",
            "status": "cancelled",
        }))
        .into_response();
    }

    response_not_found(&id)
}

// -- Helpers ------------------------------------------------------------------

fn translate_error_to_response(err: ResponsesTranslateError) -> ErrorResponse {
    let msg = err.to_string();
    let code = match err {
        ResponsesTranslateError::PreviousNotFound(_) => "invalid_request_error",
        _ => "invalid_request_error",
    };
    ErrorResponse::new(msg, code)
}

/// Split the raw generation output into a `(visible_text, reasoning?)`
/// pair for Responses-API output assembly.
///
/// The strategy mirrors the chat-completions path but operates without
/// access to the chat-template prompt suffix: we read the raw output
/// directly so we can recover the reasoning chunk for the dedicated
/// `reasoning` output item.
///
/// Three priming conventions are handled:
/// - **Inline `<think>...</think>`**: classic Qwen3/DeepSeek-R1 shape
///   when the template does not pre-open the block.
/// - **Open-primed close-only `...</think>...`**: the chat template
///   injected `<think>\n` into the prompt, so the model's first emitted
///   tokens are reasoning, followed by `</think>` and the visible
///   reply.
/// - **No `<think>` at all**: visible text is the cleaned raw output.
///   Reasoning then comes from the same sources the chat route reads
///   (#2470): replay the streaming filter first so multiple analysis segments
///   have identical text and token counts in both response modes. The parser
///   and close-only extraction remain fallbacks for unsupported marker forms.
///
/// Used by: response parity tests. The routes call
/// [`split_reply_reasoning_with`] with their whole filter configuration.
#[cfg(test)]
pub(crate) fn split_reasoning(
    raw: &str,
    parsed: Option<&crate::server::tool_calls::types::ToolCallParseResult>,
    primed_open_thinking: bool,
) -> (String, Option<String>) {
    split_tool_reply_reasoning(raw, parsed, primed_open_thinking, None)
}

/// [`split_reasoning`] for a request that parses tool calls with `tools`,
/// whose reasoning replay treats bare call blocks as the streaming filter
/// does (`chat::extract_tool_reply_reasoning`, #4044).
#[cfg(test)]
pub(crate) fn split_tool_reply_reasoning(
    raw: &str,
    parsed: Option<&crate::server::tool_calls::types::ToolCallParseResult>,
    primed_open_thinking: bool,
    tools: Option<&[crate::server::types::request::Tool]>,
) -> (String, Option<String>) {
    split_reply_reasoning(
        raw,
        parsed,
        primed_open_thinking,
        tools,
        ReasoningSources::ReplayFirst,
    )
}

/// Which reasoning source a non-streamed reply reads first: the stream
/// filter replay (`chat::extract_tool_reply_reasoning`) or the parser's own
/// `reasoning_content` (Harmony and similar formats).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReasoningSources {
    /// The Responses route: the replay, then the parser's reasoning, and the
    /// result trimmed.
    ReplayFirst,
    /// The Anthropic route: the parser's reasoning as it is, then the
    /// trimmed replay.
    ParsedFirst,
}

/// Split a non-streamed reply into `(visible, reasoning)`, shared by the
/// Responses and Anthropic routes, which differ only in the order of the
/// reasoning sources (`sources`).
///
/// Visible text is the stream filter's content for the reply
/// (`tool_calls::final_reply`, #4082), which the parser's `content` is too
/// when tool parsing ran. Reasoning that neither
/// the replay nor the parser has falls back to the text before a lone close
/// (`extract_reasoning_from_raw`), unless the reply holds calls: the
/// fallback would cut at a `</think>` that is argument text on the stream
/// (#4044).
#[cfg(test)]
pub(crate) fn split_reply_reasoning(
    raw: &str,
    parsed: Option<&crate::server::tool_calls::types::ToolCallParseResult>,
    primed_open_thinking: bool,
    tools: Option<&[crate::server::types::request::Tool]>,
    sources: ReasoningSources,
) -> (String, Option<String>) {
    let config = tool_calls::ReplyFilterConfig::new(tools, primed_open_thinking);
    // The filter reasoning `parse_tool_reply` returns with a parse.
    let replayed = parsed.map(|_| tool_calls::filtered_reply(raw, &config).reasoning);
    split_reply_reasoning_with(
        raw,
        parsed
            .zip(replayed)
            .map(|(parsed, replayed)| (parsed, replayed, None)),
        &config,
        sources,
    )
}

/// [`split_reply_reasoning`] with the route's whole stream filter
/// configuration (`config.answer_wrapper` included). `parsed`, when given,
/// is what `tool_calls::parse_tool_reply_with_spans` returned for `raw` with
/// the same `config`: the parse, the stream filter's reasoning, and the bare
/// call blocks the walk recorded. All come from the parse's one walk of the
/// reply, so nothing is replayed here (#4085), and the raw reasoning fallback
/// reads the blocks instead of replaying for them when the walk recorded
/// them (#4144).
pub(crate) fn split_reply_reasoning_with(
    raw: &str,
    parsed: Option<(
        &crate::server::tool_calls::types::ToolCallParseResult,
        Option<String>,
        Option<&[std::ops::Range<usize>]>,
    )>,
    config: &tool_calls::ReplyFilterConfig<'_>,
    sources: ReasoningSources,
) -> (String, Option<String>) {
    let (primed_open_thinking, tools) = (config.primed_open_thinking, config.tools);
    // Visible text and replayed reasoning are the stream filter's
    // (`tool_calls::final_reply`, #4082). The parser's `content` is that
    // same replay; without a parse one replay gives both channels.
    let (parsed, visible, replayed, spans) = match parsed {
        Some((p, replayed, spans)) => (Some(p), p.content.clone(), replayed, spans),
        None => {
            let reply = tool_calls::final_reply(raw, config);
            (None, reply.content, reply.reasoning, None)
        }
    };
    let holds_calls = tools.is_some() && parsed.is_some_and(|p| !p.tool_calls.is_empty());
    let replay = || replayed;
    let parser = || parsed.and_then(|p| p.reasoning_content.clone());
    let raw_fallback = || {
        if holds_calls {
            None
        } else {
            extract_reasoning_from_raw(raw, primed_open_thinking, tools, spans)
        }
    };
    let trimmed = |r: String| Some(r.trim().to_string()).filter(|r| !r.is_empty());
    let reasoning = match sources {
        ReasoningSources::ReplayFirst => replay()
            .or_else(parser)
            .or_else(raw_fallback)
            .and_then(trimmed),
        ReasoningSources::ParsedFirst => parser()
            .or_else(|| replay().and_then(trimmed))
            .or_else(raw_fallback),
    };
    (visible, reasoning)
}

/// Extract reasoning from the raw generation output, handling both the
/// inline `<think>...</think>` form and the open-primed close-only
/// `<reasoning text></think>...` form. Returns `None` if no reasoning
/// can be recovered.
///
/// The close-only form ends where the content cleanup cuts the reply
/// (`tool_calls::lone_think_close_with_spans`): with `primed` false, a close inside a
/// call block is call text, not the end of reasoning (#4067), and so is one
/// after a bare call block the stream filter enters for `tools` (#4072).
/// `spans` are those blocks when the parse's walk recorded them (#4144);
/// with `None` the reply is replayed for them.
pub(super) fn extract_reasoning_from_raw(
    raw: &str,
    primed: bool,
    tools: Option<&[crate::server::types::request::Tool]>,
    spans: Option<&[std::ops::Range<usize>]>,
) -> Option<String> {
    // Inline `<think>...</think>` block.
    if let Some(rest) = raw.strip_prefix("<think>")
        && let Some(end) = rest.find("</think>")
    {
        let reason = rest[..end].trim();
        return if reason.is_empty() {
            None
        } else {
            Some(reason.to_string())
        };
    }
    // Open-primed close-only: the prompt injected `<think>\n` so the
    // emitted text begins with the reasoning trace followed by
    // `</think>`. Anything before the close tag is the reasoning chunk;
    // we ignore content past the tag (the visible text path handles it).
    if let Some(end) = tool_calls::lone_think_close_with_spans(raw, primed, tools, spans) {
        let reason = raw[..end].trim();
        return if reason.is_empty() {
            None
        } else {
            Some(reason.to_string())
        };
    }
    None
}

/// `output_tokens_details.reasoning_tokens`: the reasoning item's text
/// encoded with the model tokenizer (#2470). Both the streamed and the
/// non-streamed reply count their own reasoning item this way, so the two
/// agree whenever their reasoning text does. Surrounding whitespace is not
/// counted, since the two arms trim it differently.
/// [`count_reasoning_tokens`] on the blocking pool, for the async non-stream
/// arm. Tiktoken BPE is quadratic per piece, so a long reasoning item must not
/// stall a tokio worker; the stream arm already counts inside its
/// `spawn_blocking` task. Same counting, so the two arms stay equal.
async fn count_reasoning_tokens_off_executor(
    tokenizer: &std::sync::Arc<crate::tokenizer::MlxcelTokenizer>,
    reasoning: Option<&str>,
) -> usize {
    let Some(text) = reasoning.map(str::trim).filter(|t| !t.is_empty()) else {
        return 0;
    };
    let tokenizer = std::sync::Arc::clone(tokenizer);
    let text = text.to_owned();
    match tokio::task::spawn_blocking(move || count_reasoning_tokens(&tokenizer, Some(&text))).await
    {
        Ok(count) => count,
        Err(err) => {
            tracing::warn!(error = %err, "reasoning token count task failed; reporting 0");
            0
        }
    }
}

/// Used by: the non-streaming arm above and the streamed run
/// ([`super::responses_run::drive_response_run`]).
pub(super) fn count_reasoning_tokens(
    tokenizer: &crate::tokenizer::MlxcelTokenizer,
    reasoning: Option<&str>,
) -> usize {
    let Some(text) = reasoning.map(str::trim).filter(|t| !t.is_empty()) else {
        return 0;
    };
    match tokenizer.encode(text, false) {
        Ok(ids) => ids.len(),
        Err(err) => {
            tracing::warn!(error = %err, "failed to count reasoning tokens; reporting 0");
            0
        }
    }
}

/// Store the finished `response` (when `store` is in effect) and append this
/// turn to its conversation.
///
/// Used by: the non-streaming arm above and [`super::responses_run::SseResponseSink`].
pub(crate) fn persist_response(
    state: &AppState,
    request: &CreateResponseRequest,
    translated: &crate::server::responses_translator::TranslatedRequest,
    response: &ResponseObject,
) {
    if !translated.effective_store {
        return;
    }
    if let Some(store) = state.responses_store.as_ref() {
        store.insert(
            response.id.clone(),
            StoredResponse {
                response: response.clone(),
                input_items: translated.canonical_input_items.clone(),
            },
        );
    }
    append_conversation_turn(state, request, translated, response);
}

/// Append this turn (the request's input, then the response's output) to the
/// request's conversation, when it names one.
///
/// Used by: [`persist_response`] and the background job sink, whose response
/// is stored by `ResponsesStore::finish_background` instead.
pub(crate) fn append_conversation_turn(
    state: &AppState,
    request: &CreateResponseRequest,
    translated: &crate::server::responses_translator::TranslatedRequest,
    response: &ResponseObject,
) {
    if let Some(conv_id) = translated.conversation_id.as_ref()
        && let Some(conv_store) = state.conversation_store.as_ref()
    {
        // The response snapshot may include compacted prior history, but
        // an append-only conversation must receive only this turn.
        let mut items: Vec<ConversationItem> = request
            .input
            .clone()
            .into_items()
            .into_iter()
            .map(ConversationItem::Input)
            .collect();
        items.extend(
            response
                .output
                .iter()
                .cloned()
                .map(ConversationItem::Output),
        );
        conv_store.append(conv_id, items);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::types::ChatCompletionRequest;
    use crate::server::types::responses_request::INPUT_IMAGE_FILE_ID_UNSUPPORTED;

    #[test]
    fn invalid_input_part_maps_to_named_400_response() {
        let response = translate_error_to_response(ResponsesTranslateError::InvalidInputPart(
            INPUT_IMAGE_FILE_ID_UNSUPPORTED.to_string(),
        ));
        assert_eq!(response.status, StatusCode::BAD_REQUEST);
        assert_eq!(response.error.error_type, "invalid_request_error");
        assert_eq!(response.error.message, INPUT_IMAGE_FILE_ID_UNSUPPORTED);
    }

    fn tools_named(name: &str) -> Vec<crate::server::types::request::Tool> {
        vec![crate::server::types::request::Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        }]
    }

    /// #4044: with declared tools a `<think>` block inside a bare call is call
    /// text, so no reasoning comes out of it; without tools the same reply
    /// still splits as before.
    #[test]
    fn split_tool_reply_reasoning_keeps_a_bare_call_block_out_of_reasoning() {
        let raw = "<function=get_time><parameter=tz><think>x</think>UTC</parameter></function>";
        let tools = tools_named("get_time");
        let parsed = tool_calls::parse_tool_calls_with_context(raw, Some(&tools), false);
        assert_eq!(parsed.tool_calls.len(), 1);
        let (_, reasoning) = split_tool_reply_reasoning(raw, Some(&parsed), false, Some(&tools));
        assert_eq!(reasoning, None);
        // A lone close inside a call's arguments is argument text too.
        let raw2 = r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#;
        let parsed = tool_calls::parse_tool_calls_with_context(raw2, Some(&tools), false);
        let (visible, reasoning) =
            split_tool_reply_reasoning(raw2, Some(&parsed), false, Some(&tools));
        assert_eq!((visible.as_str(), reasoning), ("", None));
        // Reasoning outside the call is still reasoning.
        let raw = format!("<think>r</think>{raw}");
        let parsed = tool_calls::parse_tool_calls_with_context(&raw, Some(&tools), false);
        let (_, reasoning) = split_tool_reply_reasoning(&raw, Some(&parsed), false, Some(&tools));
        assert_eq!(reasoning.as_deref(), Some("r"));
    }

    /// The primed flag keeps a primed reply's mention of a call opener inside
    /// its reasoning.
    #[test]
    fn extract_tool_reply_reasoning_honours_the_primed_flag() {
        use super::super::chat::extract_tool_reply_reasoning;
        let tools = tools_named("get_time");
        let raw = "I could use <tool_call> here</think>Answer";
        assert_eq!(
            extract_tool_reply_reasoning(raw, true, Some(&tools)).as_deref(),
            Some("I could use <tool_call> here")
        );
        // A lone close inside a call's arguments is argument text unprimed.
        let raw = r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#;
        assert_eq!(extract_tool_reply_reasoning(raw, false, Some(&tools)), None);
        assert_eq!(extract_tool_reply_reasoning("plain", false, None), None);
    }

    #[test]
    fn split_reasoning_inline_block_separates_content() {
        let (visible, reasoning) =
            split_reasoning("<think>some thoughts</think>hi there", None, false);
        assert_eq!(visible, "hi there");
        assert_eq!(reasoning.as_deref(), Some("some thoughts"));
    }

    #[test]
    fn split_reasoning_open_primed_close_only_separates_content() {
        // Qwen3 primed-open scenario: prompt injected `<think>\n`, the
        // model's emitted text begins with the reasoning trace followed
        // by `</think>` and the real reply.
        let (visible, reasoning) = split_reasoning("reasoning text</think>\n\nHello!", None, false);
        assert_eq!(visible, "Hello!");
        assert_eq!(reasoning.as_deref(), Some("reasoning text"));
    }

    #[test]
    fn split_reasoning_close_only_empty_reasoning_yields_none() {
        let (visible, reasoning) = split_reasoning("</think>\n\nGreetings.", None, false);
        assert_eq!(visible, "Greetings.");
        assert!(reasoning.is_none());
    }

    #[test]
    fn split_reasoning_no_think_block_returns_raw() {
        let (visible, reasoning) = split_reasoning("just text", None, false);
        assert_eq!(visible, "just text");
        assert!(reasoning.is_none());
    }

    // -- Harmony reasoning and reasoning_tokens (#2470) --

    /// gpt-oss reply shape from the GB10 smoke test ("What is 12 + 30?").
    const HARMONY_RAW: &str = concat!(
        "<|channel|>analysis<|message|>The user asks 12 + 30. That is 42.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>42"
    );
    const HARMONY_ANALYSIS: &str = "The user asks 12 + 30. That is 42.";

    fn weather_tool() -> crate::server::types::request::Tool {
        crate::server::types::request::Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "get_weather".to_string(),
                description: None,
                parameters: None,
            },
        }
    }

    /// One token per word or punctuation run, so counts are easy to read.
    fn word_tokenizer() -> crate::tokenizer::MlxcelTokenizer {
        let json = r#"{
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [], "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0}, "unk_token": "[UNK]"}
        }"#;
        crate::tokenizer::MlxcelTokenizer::HuggingFace(
            tokenizers::Tokenizer::from_bytes(json.as_bytes()).expect("stub tokenizer builds"),
        )
    }

    /// The reasoning item text the streaming arm accumulates: the route's
    /// `StreamFilter` fed one character per token, then flushed.
    fn streamed_reasoning(raw: &str, primed: bool) -> Option<String> {
        let mut filter = if primed {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        };
        let mut reasoning = String::new();
        let mut buf = [0u8; 4];
        for ch in raw.chars() {
            let out = filter.feed(ch.encode_utf8(&mut buf));
            reasoning.push_str(out.reasoning.as_deref().unwrap_or(""));
        }
        reasoning.push_str(filter.flush().reasoning.as_deref().unwrap_or(""));
        Some(reasoning).filter(|r| !r.is_empty())
    }

    #[test]
    fn split_reasoning_surfaces_harmony_analysis_without_tools() {
        let (visible, reasoning) = split_reasoning(HARMONY_RAW, None, false);
        assert_eq!(visible, "42");
        assert_eq!(reasoning.as_deref(), Some(HARMONY_ANALYSIS));
    }

    #[test]
    fn split_reasoning_surfaces_harmony_analysis_with_parsed_tools() {
        let tools = [weather_tool()];
        let parsed = tool_calls::parse_tool_calls(HARMONY_RAW, Some(&tools));
        let (visible, reasoning) = split_reasoning(HARMONY_RAW, Some(&parsed), false);
        assert_eq!(visible, "42");
        assert_eq!(reasoning.as_deref(), Some(HARMONY_ANALYSIS));
    }

    #[test]
    fn harmony_reply_carries_a_reasoning_output_item() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"What is 12 + 30?"}"#).unwrap();
        let (text, reasoning_text) = split_reasoning(HARMONY_RAW, None, false);
        let tokenizer = word_tokenizer();
        let reasoning_tokens = count_reasoning_tokens(&tokenizer, reasoning_text.as_deref());
        let response = build_response_object(OutboundContext {
            tool_names: None,
            timings: None,
            response_id: "resp_1".to_string(),
            model_id: "m".to_string(),
            created_at: 0.0,
            completed_at: 0.0,
            status: ResponseStatus::Completed,
            prompt_tokens: 10,
            completion_tokens: 54,
            cached_tokens: 0,
            reasoning_tokens,
            text,
            reasoning_text,
            parsed_tool_calls: None,
            max_tool_calls: None,
            request: &request,
            error: None,
            incomplete_reason: None,
            finish_reason: "stop".to_string(),
        });
        let ResponseOutputItem::Reasoning(item) = &response.output[0] else {
            panic!("first output item is not reasoning: {:?}", response.output);
        };
        let ResponseReasoningPart::ReasoningText { text } = &item.content[0];
        assert_eq!(text, HARMONY_ANALYSIS);
        let details = response.usage.output_tokens_details;
        assert_eq!(details.map(|d| d.reasoning_tokens), Some(reasoning_tokens));
        assert!(reasoning_tokens > 0);
    }

    #[test]
    fn reasoning_tokens_match_between_streamed_and_non_streamed() {
        let tokenizer = word_tokenizer();
        let tools = [weather_tool()];
        let parsed = tool_calls::parse_tool_calls(HARMONY_RAW, Some(&tools));
        // (raw, primed prompt, parsed tools)
        let cases: [(&str, bool, Option<&tool_calls::types::ToolCallParseResult>); 4] = [
            ("<think>\nAdd them: 12 + 30.\n</think>\n\n42", false, None),
            ("Add them: 12 + 30.\n</think>\n\n42", true, None),
            (HARMONY_RAW, false, None),
            (HARMONY_RAW, false, Some(&parsed)),
        ];
        for (raw, primed, parsed) in cases {
            let (_, non_streamed) = split_reasoning(raw, parsed, primed);
            let streamed = streamed_reasoning(raw, primed);
            let non_streamed_count = count_reasoning_tokens(&tokenizer, non_streamed.as_deref());
            let streamed_count = count_reasoning_tokens(&tokenizer, streamed.as_deref());
            assert!(non_streamed_count > 0, "no reasoning tokens for {raw:?}");
            assert_eq!(
                streamed_count, non_streamed_count,
                "counts differ for {raw:?}"
            );
        }
    }

    #[test]
    fn multiple_reasoning_segments_match_streamed_text_and_tokens() {
        let tokenizer = word_tokenizer();
        let tools = [weather_tool()];
        let samples = [
            concat!(
                "<|channel|>analysis<|message|>first<|end|>",
                "<|start|>assistant<|channel|>analysis<|message|>second<|end|>",
                "<|start|>assistant<|channel|>final<|message|>42<|return|>"
            ),
            "<think>first</think><think>second</think>42",
        ];
        for raw in samples {
            let parsed = tool_calls::parse_tool_calls(raw, Some(&tools));
            for parsed in [None, Some(&parsed)] {
                let (_, reasoning) = split_reasoning(raw, parsed, false);
                let streamed = streamed_reasoning(raw, false);
                assert_eq!(reasoning, streamed, "{raw:?}");
                assert_eq!(
                    count_reasoning_tokens(&tokenizer, reasoning.as_deref()),
                    count_reasoning_tokens(&tokenizer, streamed.as_deref()),
                );
            }
        }
    }

    #[test]
    fn split_reasoning_unclosed_primed_thinking_is_reasoning_only() {
        // max_tokens hit inside a primed `<think>`: the whole output is
        // reasoning and must not also surface as the message text.
        let raw = "still thinking about 12 + 30";
        let (visible, reasoning) = split_reasoning(raw, None, true);
        assert_eq!(visible, "");
        assert_eq!(reasoning.as_deref(), Some(raw));
        assert_eq!(streamed_reasoning(raw, true).as_deref(), Some(raw));
        // The route parses with the primed state it splits with.
        let tools = [weather_tool()];
        let parsed = tool_calls::parse_tool_calls_with_context(raw, Some(&tools), true);
        let (visible, reasoning) = split_reasoning(raw, Some(&parsed), true);
        assert_eq!(visible, "");
        assert_eq!(reasoning.as_deref(), Some(raw));
    }

    #[tokio::test]
    async fn off_executor_count_matches_the_blocking_count() {
        let tokenizer = std::sync::Arc::new(word_tokenizer());
        for text in [None, Some(" \n "), Some(HARMONY_ANALYSIS)] {
            assert_eq!(
                count_reasoning_tokens_off_executor(&tokenizer, text).await,
                count_reasoning_tokens(&tokenizer, text),
                "{text:?}"
            );
        }
    }

    #[test]
    fn reasoning_tokens_are_zero_without_reasoning() {
        let tokenizer = word_tokenizer();
        assert_eq!(count_reasoning_tokens(&tokenizer, None), 0);
        assert_eq!(count_reasoning_tokens(&tokenizer, Some(" \n ")), 0);
        assert_eq!(count_reasoning_tokens(&tokenizer, Some("one two.")), 3);
    }

    // -- no-effective-input rejection (issue #773), exercised on the
    // translated request the create_response handler actually checks.

    fn translate(body: &str) -> ChatCompletionRequest {
        let request: CreateResponseRequest = serde_json::from_str(body).unwrap();
        responses_request_to_chat(&request, None, None)
            .expect("translation should succeed")
            .chat_request
    }

    #[test]
    fn responses_route_rejects_empty_string_input() {
        let chat_request = translate(r#"{"model":"m","input":""}"#);
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_rejects_whitespace_only_input() {
        let chat_request = translate(r#"{"model":"m","input":"   "}"#);
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_rejects_content_list_with_only_empty_text() {
        let chat_request = translate(
            r#"{"model":"m","input":[
                {"type":"message","role":"user","content":[{"type":"text","text":""}]}
            ]}"#,
        );
        assert!(!request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_accepts_image_only_input() {
        let chat_request = translate(
            r#"{"model":"m","input":[
                {"type":"message","role":"user","content":[
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}
                ]}
            ]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_accepts_normal_text_input() {
        let chat_request = translate(r#"{"model":"m","input":"Hello there"}"#);
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_history_with_real_content_passes_despite_empty_last_message() {
        let chat_request = translate(
            r#"{"model":"m","input":[
                {"type":"message","role":"user","content":"What is the capital of France?"},
                {"type":"message","role":"assistant","content":"Paris."},
                {"type":"message","role":"user","content":""}
            ]}"#,
        );
        assert!(request_has_effective_input(&chat_request));
    }

    #[test]
    fn responses_route_non_empty_instructions_count_as_effective_input() {
        // `instructions` is translated into a leading system message (see
        // `responses_request_to_chat`), so a request with blank `input` but
        // real `instructions` is not degenerate — documented behavior, not
        // an oversight.
        let chat_request =
            translate(r#"{"model":"m","input":"","instructions":"You are a helpful assistant."}"#);
        assert!(request_has_effective_input(&chat_request));
    }

    // -- XTC (Exclude Top Choices) request validation on /v1/responses --
    //
    // `CreateResponseRequest` flattens `SamplingParams`, and the translator
    // forwards it into `translated.chat_request.params`. These tests walk the
    // same translate-then-validate path as `create_response` and confirm the
    // shared `validate_xtc_params` gate rejects out-of-range values.

    #[test]
    fn responses_rejects_out_of_range_xtc_probability() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hi","xtc_probability":2.0}"#).unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        assert_eq!(
            validate_xtc_params(
                translated.chat_request.params.xtc_threshold,
                translated.chat_request.params.xtc_probability,
            ),
            Err("xtc_probability must be between 0.0 and 1.0")
        );
    }

    #[test]
    fn responses_forwards_ignore_eos_into_generate_options() {
        // #3386: the flattened `SamplingParams` carries `ignore_eos`, so
        // `/v1/responses` resolves it like `/v1/chat/completions`.
        use crate::server::ServerConfig;
        use crate::server::routes::chat::build_generate_options;

        for (default, body, expected) in [
            (
                false,
                r#"{"model":"m","input":"hi","ignore_eos":true}"#,
                true,
            ),
            (
                true,
                r#"{"model":"m","input":"hi","ignore_eos":false}"#,
                false,
            ),
            (true, r#"{"model":"m","input":"hi"}"#, true),
        ] {
            let config = ServerConfig {
                default_ignore_eos: default,
                ..ServerConfig::default()
            };
            let request: CreateResponseRequest = serde_json::from_str(body).unwrap();
            let translated = responses_request_to_chat(&request, None, None).unwrap();
            assert_eq!(
                build_generate_options(&translated.chat_request.params, &config, false).ignore_eos,
                expected,
                "{body}"
            );
        }
    }

    #[test]
    fn responses_accepts_p_less_bool() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hi","p_less":true}"#).unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        assert_eq!(translated.chat_request.params.p_less, Some(true));
    }

    #[test]
    fn responses_rejects_negative_top_n_sigma() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hi","top_n_sigma":-2.0}"#).unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        // The flattened `SamplingParams` clone forwards the field, so the
        // handler's gate sees it.
        assert_eq!(translated.chat_request.params.top_n_sigma, Some(-2.0));
        assert_eq!(
            validate_top_n_sigma(translated.chat_request.params.top_n_sigma),
            Err("top_n_sigma must be >= 0.0")
        );
    }

    #[test]
    fn responses_rejects_above_one_typical_p() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hi","typical_p":1.5}"#).unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        assert_eq!(translated.chat_request.params.typical_p, Some(1.5));
        assert_eq!(
            validate_typical_p(translated.chat_request.params.typical_p),
            Err("typical_p must be in (0.0, 1.0]")
        );
    }

    #[test]
    fn responses_rejects_out_of_range_xtc_threshold() {
        let request: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hi","xtc_threshold":-0.1}"#).unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        assert_eq!(
            validate_xtc_params(
                translated.chat_request.params.xtc_threshold,
                translated.chat_request.params.xtc_probability,
            ),
            Err("xtc_threshold must be between 0.0 and 0.5")
        );
    }

    #[test]
    fn responses_accepts_in_range_xtc() {
        let request: CreateResponseRequest = serde_json::from_str(
            r#"{"model":"m","input":"hi","xtc_probability":0.5,"xtc_threshold":0.1}"#,
        )
        .unwrap();
        let translated = responses_request_to_chat(&request, None, None).unwrap();
        assert!(
            validate_xtc_params(
                translated.chat_request.params.xtc_threshold,
                translated.chat_request.params.xtc_probability,
            )
            .is_ok()
        );
    }
}

#[cfg(test)]
#[path = "responses_cancel_route_tests.rs"]
mod responses_cancel_route_tests;
