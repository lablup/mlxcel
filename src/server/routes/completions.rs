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

//! OpenAI-compatible text completions adapter.
//!
//! Policy for defaults, sampling, and streaming stays in shared server helpers;
//! this module only translates the HTTP request/response shape.

use std::collections::HashMap;
use std::fmt::Write as _;

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use mlxcel_core::sampling::{LogprobsConfig, TokenLogprobData};

use crate::server::batch::RequestPriority;
use crate::server::config::ReasoningBudgetOverride;
use crate::server::media::MediaRequestMetadata;
use crate::server::request_options::resolve_server_max_tokens_with_live;
use crate::server::streaming::{sse_channel_resumable, sse_queue_events, sse_response};
use crate::server::structured::build_constraint_from_response_format;
use crate::server::thinking_budget::{pick_budget_alias, resolve_request_budget};
use crate::server::types::response::CompletionLogprobs;
use crate::server::types::{CompletionChunk, CompletionRequest, CompletionResponse, ErrorResponse};
use crate::server::{AppState, LiveSettings};
use crate::tokenizer::MlxcelTokenizer;

use super::chat::{
    build_generate_options_with_live, build_raw_prompt_cache_context, decode_token,
    logprob_token_bytes, parse_priority_header, structured_error_to_response, validate_top_n_sigma,
    validate_typical_p, validate_xtc_params,
};

#[cfg(test)]
#[path = "completion_prompt_tests.rs"]
mod completion_prompt_tests;

#[cfg(test)]
#[path = "completion_logprobs_tests.rs"]
mod completion_logprobs_tests;

fn generation_error_to_response(err: anyhow::Error) -> ErrorResponse {
    super::generation_error_to_response(err)
}

/// The string a token is reported under in the legacy `tokens` and
/// `top_logprobs` fields, given its decoded text and its raw bytes.
///
/// A token holding part of a multi-byte character decodes to U+FFFD on its
/// own, so every such candidate would share the `top_logprobs` key `"\u{FFFD}"`
/// and overwrite the others (#3836). Such a token is reported under its raw
/// bytes in OpenAI's legacy form instead (`bytes:\xf0\x9f`, lowercase hex);
/// every other token keeps its decoded text. `text` and `text_offset` are not
/// affected.
fn completion_token_key(text: String, raw_bytes: &[u8]) -> String {
    if !text.contains('\u{FFFD}') {
        return text;
    }
    let mut key = String::with_capacity("bytes:".len() + raw_bytes.len() * 4);
    key.push_str("bytes:");
    for byte in raw_bytes {
        // Writing into a `String` cannot fail.
        let _ = write!(key, "\\x{byte:02x}");
    }
    key
}

/// [`completion_token_key`] for a token id.
fn decoded_completion_token_key(tokenizer: &MlxcelTokenizer, token_id: i32) -> String {
    let text = decode_token(tokenizer, token_id);
    let raw_bytes = logprob_token_bytes(tokenizer, token_id, &text);
    completion_token_key(text, &raw_bytes)
}

/// The `top_logprobs` map of one position: up to `top_k` alternatives keyed by
/// [`completion_token_key`], or `None` when none were requested or recorded.
///
/// Alternatives arrive in descending probability, so a key two candidates
/// still share (distinct tokens with the same text) keeps the first, highest
/// logprob.
fn completion_top_logprobs(
    tokenizer: &MlxcelTokenizer,
    lp: &TokenLogprobData,
    top_k: usize,
) -> Option<HashMap<String, f32>> {
    if top_k == 0 || lp.top_alternatives.is_empty() {
        return None;
    }
    let mut map = HashMap::with_capacity(top_k.min(lp.top_alternatives.len()));
    for &(alt_id, alt_lp) in lp.top_alternatives.iter().take(top_k) {
        map.entry(decoded_completion_token_key(tokenizer, alt_id))
            .or_insert(alt_lp);
    }
    Some(map)
}

/// Build a `CompletionLogprobs` from a list of `TokenLogprobData` (legacy format).
///
/// `text` is the completion the entries produced. Each `text_offset` is where
/// the token's text starts in it, as the streamed chunks report it: a token
/// holding part of a character sits at that character's start, and no offset
/// runs past the text (#3801).
fn build_completion_logprobs(
    tokenizer: &MlxcelTokenizer,
    lp_data: &[TokenLogprobData],
    top_k: usize,
    text: &str,
) -> CompletionLogprobs {
    let mut tokens = Vec::with_capacity(lp_data.len());
    let mut token_logprobs = Vec::with_capacity(lp_data.len());
    let mut text_offset = Vec::with_capacity(lp_data.len());
    let mut top_logprobs_list = Vec::with_capacity(lp_data.len());

    let mut byte_offset: usize = 0;

    for lp in lp_data {
        let token_text = decode_token(tokenizer, lp.token_id);
        let mut offset = byte_offset.min(text.len());
        while !text.is_char_boundary(offset) {
            offset -= 1;
        }
        text_offset.push(offset);
        let token_bytes = logprob_token_bytes(tokenizer, lp.token_id, &token_text);
        byte_offset += token_bytes.len();
        tokens.push(completion_token_key(token_text, &token_bytes));
        token_logprobs.push(lp.logprob);
        top_logprobs_list.push(completion_top_logprobs(tokenizer, lp, top_k));
    }

    CompletionLogprobs {
        tokens,
        token_logprobs,
        text_offset,
        top_logprobs: top_logprobs_list,
    }
}

/// Build a streaming `CompletionLogprobs` for a single token chunk.
fn build_single_token_completion_logprobs(
    tokenizer: &MlxcelTokenizer,
    lp: &TokenLogprobData,
    top_k: usize,
    char_offset: usize,
) -> CompletionLogprobs {
    CompletionLogprobs {
        tokens: vec![decoded_completion_token_key(tokenizer, lp.token_id)],
        token_logprobs: vec![lp.logprob],
        text_offset: vec![char_offset],
        top_logprobs: vec![completion_top_logprobs(tokenizer, lp, top_k)],
    }
}

/// POST /v1/completions
pub async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let mut request = match super::parse_json_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    // Resolve a nested `extra_body.cache_salt` once, under the Chat rule
    // (#4106), and keep only the resolved value: everything below reads
    // `request.cache_salt`. A malformed nested salt is a 400, never dropped
    // into the shared unsalted pool. The message does not quote the value.
    match request.resolve_cache_salt() {
        Ok(salt) => request.cache_salt = salt,
        Err(err) => {
            return ErrorResponse::new(err.to_string(), "invalid_request_error").into_response();
        }
    }
    let prompt = match request.prompt.single_prompt() {
        Ok(prompt) => prompt.to_owned(),
        Err(message) => {
            return ErrorResponse::new(message, "invalid_request_error").into_response();
        }
    };
    let live = state.live();
    if let Some(response) = super::generation_not_available(&state) {
        return response.into_response();
    }

    // Validate logprobs range per OpenAI spec (0-5 for legacy completions)
    if let Some(top) = request.logprobs
        && top > 5
    {
        return ErrorResponse::new("logprobs must be between 0 and 5", "invalid_request_error")
            .into_response();
    }

    // Validate XTC (Exclude Top Choices) sampling parameter ranges before any
    // generation work begins.
    if let Err(message) =
        validate_xtc_params(request.params.xtc_threshold, request.params.xtc_probability)
    {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }
    if let Err(message) = validate_top_n_sigma(request.params.top_n_sigma) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }
    if let Err(message) = validate_typical_p(request.params.typical_p) {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }

    // validate thinking_budget_tokens early.
    let effective_max_tokens =
        resolve_server_max_tokens_with_live(&state.config, &live, request.params.max_tokens);
    let raw_budget = pick_budget_alias(
        request.params.thinking_budget_tokens,
        request.params.thinking_token_budget,
        request.params.thinking_budget,
    );
    let budget_override =
        match resolve_request_budget(raw_budget, live.reasoning_budget, effective_max_tokens) {
            Ok(effective) => ReasoningBudgetOverride::Explicit(effective),
            Err(err) => {
                return ErrorResponse::new(err.to_string(), "invalid_request_error")
                    .into_response();
            }
        };

    // + H2: build the structured-output constraint up
    // front. Grammar compilation can be slow on adversarial schemas, so
    // we run it on `spawn_blocking` rather than blocking the Tokio
    // runtime thread. Returns `None` when no `response_format` was
    // supplied.
    let structured = {
        let tokenizer = state.tokenizer.clone();
        let response_format = request.response_format.clone();
        match tokio::task::spawn_blocking(move || {
            build_constraint_from_response_format(tokenizer.as_ref(), response_format.as_ref())
        })
        .await
        {
            Ok(Ok(opt)) => opt,
            Ok(Err(err)) => return structured_error_to_response(err).into_response(),
            Err(join_err) => {
                tracing::error!("structured-output build task panicked: {join_err}");
                return ErrorResponse::new("structured-output preparation failed", "server_error")
                    .into_response();
            }
        }
    };

    let priority = parse_priority_header(&headers);
    if request.stream {
        // b10621 resumable streams (#1444): `X-Conversation-Id` attaches a
        // replayable session, scoped to the presenting API key.
        let resumable = super::chat::ResumableStreamContext {
            conversation_id: super::stream::conversation_id_from_headers(&headers),
            owner: super::stream::request_stream_owner(&state, &headers),
        };
        stream_completion(
            state,
            live,
            request,
            prompt,
            priority,
            budget_override,
            structured,
            resumable,
        )
        .await
    } else {
        non_stream_completion(
            state,
            live,
            request,
            prompt,
            priority,
            budget_override,
            structured,
        )
        .await
        .into_response()
    }
}

async fn non_stream_completion(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: CompletionRequest,
    prompt: String,
    priority: RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
) -> Result<Json<CompletionResponse>, ErrorResponse> {
    // Queue-depth admission control: reject when prefill queue is full
    if !state.can_accept_request() {
        return Err(ErrorResponse::service_unavailable(
            "All slots are busy. Please try again later.",
        ));
    }

    let request_id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let model_id = state.display_model_id().to_string();

    // `/v1/completions` has no tool-shaped prompt signal. Since issue #977 a
    // grammar constraint alone does not arm the Gemma 4 family default.
    let mut options =
        build_generate_options_with_live(&request.params, &state.config, &live, false);
    options.priority = priority;
    options.reasoning_budget = budget_override;
    // `/v1/completions` takes a raw prompt just like `/completion`;
    // the request body is not routed through the chat template so the prompt
    // is not primed with `<think>\n`. Override the chat-oriented default from
    // `build_generate_options` so the scheduler waits for the model to emit
    // `<think>` itself before counting reasoning tokens.
    options.thinking_enter_block_on_start = false;
    // forward structured-output constraint into the worker.
    options.structured = structured;
    // b10621 `--cache-prompt` coverage (#1473): the prompt-prefix cache used
    // to reach the chat-shaped routes only, so a long shared prefix sent here
    // was re-prefilled on every request whatever the flag said. This route has
    // no per-request `cache_prompt` field, so the server-wide switch governs.
    options.prompt_cache_ctx =
        build_raw_prompt_cache_context(&state, None, request.cache_salt.as_ref());

    // In the legacy format, `logprobs` is a number (top-k); 0 means return only
    // the selected token's log-prob, None means don't return logprobs at all.
    let top_k = request.logprobs.unwrap_or(0) as usize;
    let logprobs_enabled = request.logprobs.is_some();
    if logprobs_enabled {
        options.logprobs = LogprobsConfig {
            enabled: true,
            top_k,
            source: Default::default(),
        };
    }

    // Slot accounting (#1440): ties this request to a numbered slot for
    // GET /slots. Taken before `options` moves into the provider call.
    let slot = std::sync::Arc::new(state.slots.begin(
        &prompt,
        super::slots::slot_params_json(&options, false),
        Some(options.max_tokens as i64),
    ));
    // Generate on the model provider's worker thread.
    let result = super::nonstream_generation::generate_while_connected(
        &state,
        &live,
        &slot,
        super::nonstream_generation::GenerationInput::text(prompt, options),
    )
    .await
    .map_err(generation_error_to_response)?;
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

    // Build legacy-format logprobs if requested
    let logprobs = result.logprobs.as_deref().and_then(|lp_data| {
        if lp_data.is_empty() || !logprobs_enabled {
            None
        } else {
            Some(build_completion_logprobs(
                &state.tokenizer,
                lp_data,
                top_k,
                &result.text,
            ))
        }
    });

    Ok(Json(
        CompletionResponse::new_with_logprobs(
            request_id,
            model_id,
            result.text,
            result.prompt_tokens,
            result.completion_tokens,
            Some(result.finish_reason),
            logprobs,
        )
        // #1473: this route now consults the prompt cache, so report what it
        // supplied. Always present when the cache is on, so a client can tell
        // "cache on, cold" from "cache off".
        .with_cached_tokens(result.cached_tokens, state.prompt_cache.is_some()),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn stream_completion(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: CompletionRequest,
    prompt: String,
    priority: RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
    resumable: super::chat::ResumableStreamContext,
) -> Response {
    // Queue-depth admission control: return 503 before opening SSE stream
    if !state.can_accept_request() {
        return ErrorResponse::service_unavailable("All slots are busy. Please try again later.")
            .into_response();
    }

    let request_id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let model_id = state.display_model_id().to_string();
    // `/v1/completions` has no tool-shaped prompt signal. Since issue #977 a
    // grammar constraint alone does not arm the Gemma 4 family default.
    let mut options =
        build_generate_options_with_live(&request.params, &state.config, &live, false);
    options.priority = priority;
    options.reasoning_budget = budget_override;
    options.diffusion.diffusing = request.params.diffusion.diffusing;
    // see non_stream_completion — raw-text endpoint, no
    // `<think>\n` priming, so the scheduler must wait for the model to
    // emit `<think>` itself before counting reasoning tokens.
    options.thinking_enter_block_on_start = false;
    // forward structured-output constraint into the worker.
    options.structured = structured;
    // b10621 `--cache-prompt` coverage (#1473): the prompt-prefix cache used
    // to reach the chat-shaped routes only, so a long shared prefix sent here
    // was re-prefilled on every request whatever the flag said. This route has
    // no per-request `cache_prompt` field, so the server-wide switch governs.
    options.prompt_cache_ctx =
        build_raw_prompt_cache_context(&state, None, request.cache_salt.as_ref());

    // #1473: this route now consults the prompt cache, so the streaming usage
    // chunk reports what it supplied, exactly as the chat stream does.
    let prompt_cache_enabled = state.prompt_cache.is_some();
    // Extract include_usage before request is moved into the closure
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    // In the legacy format, `logprobs` is a number (top-k); 0 means return only
    // the selected token's log-prob, None means don't return logprobs at all.
    let top_k = request.logprobs.unwrap_or(0) as usize;
    let logprobs_enabled = request.logprobs.is_some();
    if logprobs_enabled {
        options.logprobs = LogprobsConfig {
            enabled: true,
            top_k,
            source: Default::default(),
        };
    }

    let queue_reservation = match state.model_provider.reserve_single_stream_queue_slot() {
        Ok(reservation) => reservation,
        Err(err) => return generation_error_to_response(err).into_response(),
    };

    // b10621 `reasoning_control` (#1444): arm realtime reasoning control and
    // make the completion addressable by its `cmpl-...` id for the lifetime
    // of the generation task.
    let control_force = (request.params.reasoning_control == Some(true))
        .then(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
    options.reasoning_control = control_force.clone();
    let control_registration = state.completion_controls.register(
        request_id.clone(),
        control_force,
        resumable.owner.clone(),
    );

    // b10621 resumable stream (#1444): tee the SSE payloads into the
    // conversation's session when `X-Conversation-Id` was sent.
    let session = resumable.conversation_id.as_deref().map(|cid| {
        state
            .stream_sessions
            .create_or_replace(cid, resumable.owner.clone())
    });

    // sse_channel also returns an SseKeepAlive that sends periodic
    // SSE comment events to prevent proxy/client idle-timeout disconnects
    // during long prefill phases.
    let queue = sse_queue_events(state.denoising_previews && request.params.diffusion.diffusing);
    let (events, stream, cancelled, keepalive) =
        sse_channel_resumable(queue, state.config.sse_ping_interval, session);

    // Clone for the spawned task
    let request_id_clone = request_id.clone();
    let model_id_clone = model_id.clone();
    let finish_events = events.clone();
    let tokenizer = state.tokenizer.clone();

    // Spawn a blocking task to handle generation
    let admission =
        crate::server::model_provider::AdmissionWaiter::arm(&mut options, cancelled.clone());

    tokio::task::spawn_blocking(move || {
        // Unregister the completion-control entry when this task exits, on
        // every path (#1444).
        let _control_registration = control_registration;
        // Slot accounting (#1440); see the non-streaming arm above.
        let slot = state.slots.begin(
            &prompt,
            super::slots::slot_params_json(&options, true),
            Some(options.max_tokens as i64),
        );
        // Use logprobs-aware streaming
        let token_events = finish_events.clone();
        let request_id_inner = request_id_clone.clone();
        let model_id_inner = model_id_clone.clone();
        let mut char_offset: usize = 0;

        let mut snapshot_mode = false;
        let result = state
            .model_provider
            .generate_streaming_with_meta_reserved_live(
                prompt,
                options,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                MediaRequestMetadata::default(),
                queue_reservation,
                cancelled,
                &live,
                |token, meta, lp_data| {
                    if meta.diffusion_snapshot {
                        let first = !snapshot_mode;
                        snapshot_mode = true;
                        if first && token.is_empty() {
                            return;
                        }
                        let chunk = CompletionChunk::content(
                            request_id_inner.clone(),
                            model_id_inner.clone(),
                            token,
                        );
                        let _ = token_events.json(&chunk);
                        return;
                    }
                    // A held-back partial-UTF-8 token arrives with empty text
                    // and keeps its logprobs (#3801): it still needs a chunk so
                    // `logprobs.tokens` has one entry per sampled token. Without
                    // logprobs an empty piece carries nothing, so skip it.
                    if token.is_empty() && !(logprobs_enabled && lp_data.is_some()) {
                        return;
                    }
                    if !token.is_empty() {
                        slot.on_token(&token);
                    }
                    let logprobs = if logprobs_enabled {
                        lp_data.as_ref().map(|lp| {
                            let chunk_lp = build_single_token_completion_logprobs(
                                &tokenizer,
                                lp,
                                top_k,
                                char_offset,
                            );
                            char_offset += token.len();
                            chunk_lp
                        })
                    } else {
                        None
                    };
                    let chunk = CompletionChunk::content_with_logprobs(
                        request_id_inner.clone(),
                        model_id_inner.clone(),
                        token,
                        logprobs,
                    );
                    let _ = token_events.json(&chunk);
                },
                |stats| {
                    slot.on_prefill_progress(
                        stats.prompt_tokens,
                        stats.cached_tokens,
                        stats.processed,
                    );
                },
            );
        // From here a client disconnect is not a cancel.
        finish_events.generation_finished(result.as_ref().is_ok_and(|r| r.ran_to_end));

        if let Ok(r) = &result {
            slot.finish(
                r.prompt_tokens,
                r.cached_tokens,
                r.completion_tokens,
                &r.text,
            );
        }

        // The stream is already open, so a failure travels as a frame, ahead
        // of the finish chunk (#2877).
        if let Err(err) = &result {
            let _ = finish_events.json(&super::generation_error_response(err));
        }

        // Send finish chunk
        let finish_reason = match &result {
            Ok(r) => r.finish_reason.clone(),
            Err(_) => "error".to_string(),
        };
        let mut finish = CompletionChunk::finish(
            request_id_clone.clone(),
            model_id_clone.clone(),
            finish_reason,
        );
        if snapshot_mode && let Ok(r) = &result {
            finish.choices[0].text.clone_from(&r.text);
        }
        let _ = finish_events.json(&finish);

        // Send usage chunk if requested (stream_options.include_usage)
        if include_usage && let Ok(ref r) = result {
            let usage_chunk = CompletionChunk::usage_with_cache(
                request_id_clone.clone(),
                model_id_clone.clone(),
                r.prompt_tokens,
                r.completion_tokens,
                r.cached_tokens,
                prompt_cache_enabled,
            );
            let _ = finish_events.json(&usage_chunk);
        }

        finish_events.done();
    });

    if let Err(error) = admission.wait().await {
        return generation_error_to_response(error).into_response();
    }

    sse_response(stream, keepalive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::types::CompletionPrompt;

    /// Issue #3801: a split character gets one entry per token, and the
    /// non-streaming `text_offset`s match the streamed ones (each token of the
    /// character at its start) instead of running past the text by the width
    /// of a U+FFFD per byte token.
    #[test]
    fn completion_logprob_offsets_stay_inside_the_text_for_a_split_character() {
        let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
        let ids = [0x61, 0xED, 0x95, 0x9C, 0x62];
        let lp_data: Vec<TokenLogprobData> = ids
            .iter()
            .map(|&id| TokenLogprobData {
                token_id: id,
                logprob: -0.5,
                top_alternatives: Vec::new(),
            })
            .collect();
        let text = "a\u{D55C}b";
        let lp = build_completion_logprobs(&tokenizer, &lp_data, 0, text);
        assert_eq!(lp.tokens.len(), ids.len());
        assert_eq!(lp.text_offset, vec![0, 1, 1, 1, 4]);
    }

    #[test]
    fn openai_completions_resolve_ignore_eos_over_server_default() {
        use crate::server::ServerConfig;
        use crate::server::routes::chat::build_generate_options;
        use crate::server::types::ChatCompletionRequest;
        use serde_json::json;

        for (default, requested, expected) in [
            (false, Some(true), true),
            (true, Some(false), false),
            (true, None, true),
            (false, None, false),
        ] {
            let config = ServerConfig {
                default_ignore_eos: default,
                ..ServerConfig::default()
            };
            let mut completion = json!({"model":"m","prompt":"hi"});
            let mut chat = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
            if let Some(value) = requested {
                completion["ignore_eos"] = json!(value);
                chat["ignore_eos"] = json!(value);
            }
            let completion: CompletionRequest = serde_json::from_value(completion).unwrap();
            let chat: ChatCompletionRequest = serde_json::from_value(chat).unwrap();
            for params in [&completion.params, &chat.params] {
                assert_eq!(
                    build_generate_options(params, &config, false).ignore_eos,
                    expected
                );
            }
        }
    }

    // -- XTC (Exclude Top Choices) request validation on /v1/completions --
    //
    // `CompletionRequest` flattens `SamplingParams`, so `xtc_probability` /
    // `xtc_threshold` are reachable off `request.params`. These tests exercise
    // the same field access the `completions` handler performs and confirm the
    // shared `validate_xtc_params` gate rejects out-of-range values.

    #[test]
    fn completions_rejects_out_of_range_xtc_probability() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","xtc_probability":2.0}"#).unwrap();
        assert_eq!(
            validate_xtc_params(request.params.xtc_threshold, request.params.xtc_probability),
            Err("xtc_probability must be between 0.0 and 1.0")
        );
    }

    #[test]
    fn completions_rejects_out_of_range_xtc_threshold() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","xtc_threshold":-0.1}"#).unwrap();
        assert_eq!(
            validate_xtc_params(request.params.xtc_threshold, request.params.xtc_probability),
            Err("xtc_threshold must be between 0.0 and 0.5")
        );
    }

    #[test]
    fn completions_rejects_negative_top_n_sigma() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","top_n_sigma":-1.0}"#).unwrap();
        assert_eq!(
            validate_top_n_sigma(request.params.top_n_sigma),
            Err("top_n_sigma must be >= 0.0")
        );
    }

    #[test]
    fn completions_accepts_p_less_bool() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","p_less":true}"#).unwrap();
        assert_eq!(request.params.p_less, Some(true));
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi"}"#).unwrap();
        assert_eq!(request.params.p_less, None);
    }

    #[test]
    fn completions_accepts_positive_top_n_sigma() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","top_n_sigma":1.5}"#).unwrap();
        assert_eq!(request.params.top_n_sigma, Some(1.5));
        assert!(validate_top_n_sigma(request.params.top_n_sigma).is_ok());
    }

    #[test]
    fn completions_rejects_zero_typical_p() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","typical_p":0.0}"#).unwrap();
        assert_eq!(
            validate_typical_p(request.params.typical_p),
            Err("typical_p must be in (0.0, 1.0]")
        );
    }

    #[test]
    fn completions_accepts_typical_p_in_range() {
        let request: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"hi","typical_p":0.5}"#).unwrap();
        assert_eq!(request.params.typical_p, Some(0.5));
        assert!(validate_typical_p(request.params.typical_p).is_ok());
    }

    #[test]
    fn completions_accepts_in_range_xtc() {
        let request: CompletionRequest = serde_json::from_str(
            r#"{"model":"m","prompt":"hi","xtc_probability":0.5,"xtc_threshold":0.1}"#,
        )
        .unwrap();
        assert!(
            validate_xtc_params(request.params.xtc_threshold, request.params.xtc_probability)
                .is_ok()
        );
    }

    // -- no-effective-input decision for /v1/completions (issue #806) --
    //
    // Unlike the chat-shaped routes, `/v1/completions` deliberately allows a
    // fully empty prompt through (unconditional generation from BOS is a
    // legitimate base-model use case) while still rejecting
    // whitespace-only-but-nonempty prompts, which have no such legitimate
    // reading. These tests exercise the same shared `single_prompt` policy
    // that all three completion entry points call before dispatch.

    #[test]
    fn completions_rejects_whitespace_only_spaces() {
        assert!(
            CompletionPrompt::Text("   ".into())
                .single_prompt()
                .is_err()
        );
    }

    #[test]
    fn completions_rejects_whitespace_only_newline() {
        assert!(CompletionPrompt::Text("\n".into()).single_prompt().is_err());
    }

    #[test]
    fn completions_rejects_whitespace_only_tabs_and_mixed() {
        assert!(
            CompletionPrompt::Text("\t \n\t".into())
                .single_prompt()
                .is_err()
        );
    }

    /// Pinned regression test: an empty prompt (`""`) is an intentional
    /// unconditional-generation request on `/v1/completions` (issue #806)
    /// and must NOT be rejected by the guard. This test exists specifically
    /// so a future change cannot silently regress that decision back to
    /// rejecting empty prompts.
    #[test]
    fn completions_allows_fully_empty_prompt() {
        assert_eq!(CompletionPrompt::Text("".into()).single_prompt(), Ok(""));
    }

    #[test]
    fn completions_allows_normal_prompt() {
        assert_eq!(
            CompletionPrompt::Text("Hello, world".into()).single_prompt(),
            Ok("Hello, world")
        );
    }

    #[test]
    fn completions_no_effective_input_error_matches_issue_773_spec() {
        // The handler's whitespace-only-prompt rejection must surface the
        // same HTTP 400 `invalid_request_error` shape and message string as
        // the #773 guard used on the chat-shaped routes.
        let response = ErrorResponse::new(
            "Request must include at least one non-empty message content or media input.",
            "invalid_request_error",
        );
        assert_eq!(response.status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(response.error.error_type, "invalid_request_error");
        assert_eq!(
            response.error.message,
            "Request must include at least one non-empty message content or media input."
        );
    }

    #[test]
    fn completions_deserializes_empty_and_whitespace_prompts() {
        // Confirms `{"prompt":""}` and a whitespace-only prompt both pass
        // deserialization (required prompt, not `Option`), so the guard
        // is the only line of defense before dispatch.
        let empty: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":""}"#).unwrap();
        assert_eq!(empty.prompt.single_prompt(), Ok(""));

        let whitespace: CompletionRequest =
            serde_json::from_str(r#"{"model":"m","prompt":"  \n\t"}"#).unwrap();
        assert!(whitespace.prompt.single_prompt().is_err());
    }
}
