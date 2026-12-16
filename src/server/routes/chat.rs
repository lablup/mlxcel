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

//! OpenAI-compatible chat completions adapter.
//!
//! This file should stay thin: it flattens the HTTP request, delegates prompt
//! preparation and option merging to shared helpers, and streams chunk payloads
//! back through `server/streaming.rs`.

use std::sync::atomic::Ordering;

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use mlxcel_core::sampling::TokenLogprobData;

use crate::server::batch::RequestPriority;
use crate::server::chat_request::{
    prepare_chat_request_with_cache_and_video_allowlist, resolve_effective_kwargs,
};
use crate::server::chat_template::ChatTemplateProcessor;
use crate::server::config::{PromptCacheRequestContext, ReasoningBudgetOverride};
use crate::server::prompt_cache::key::{
    MultimodalDigest, multimodal_digest_from_vecs, resolve_session_key, template_sig,
};
use crate::server::request_options::{
    RequestOptionOverrides, build_server_generate_options_with_live,
};
use crate::server::stream_session::{PendingStream, StreamOwner};
use crate::server::streaming::{sse_channel_resumable, sse_response};
use crate::server::structured::{
    StructuredOutputConstraint, StructuredOutputError, build_constraint_from_response_format,
    build_lark_constraint,
};
use crate::server::tool_calls;
use crate::server::tool_calls::ToolCallFormat;
use crate::server::tool_calls::stream_filter::{FilterOutput, StreamFilter};
use crate::server::types::request::ToolChoice;
use crate::server::types::response::{ChatLogprobs, TokenLogprob, TopLogprob};
use crate::server::types::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ErrorResponse,
    SamplingParams,
};
use crate::server::{AppState, LiveSettings, ServerConfig, ServerGenerateOptions};
use crate::tokenizer::MlxcelTokenizer;

/// Map a [`StructuredOutputError`] to an HTTP error response.
///
/// Schema-shape problems and unsupported variants are 400; anything else
/// (matcher build failures, tokenizer adaptation issues) is 500.
///
/// `SchemaTooLarge` is treated as 400 (`invalid_request_error`) because the
/// fault is in the user-supplied schema. The error message — which already
/// avoids leaking llguidance internals — is safe to surface to the client
/// directly so they can correct their input.
pub(crate) fn structured_error_to_response(err: StructuredOutputError) -> ErrorResponse {
    match err {
        StructuredOutputError::InvalidRequest(_)
        | StructuredOutputError::InvalidSchema(_)
        | StructuredOutputError::SchemaTooLarge(_)
        | StructuredOutputError::InvalidGrammar(_) => {
            ErrorResponse::new(err.to_string(), "invalid_request_error")
        }
        StructuredOutputError::UnsupportedTokenizer(_) | StructuredOutputError::Matcher(_) => {
            ErrorResponse::new(err.to_string(), "server_error")
        }
    }
}

fn tool_call_parse_error(detail: &str) -> ErrorResponse {
    let mut response = ErrorResponse::internal_server_error(detail);
    response.error.code = Some("tool_call_parse_error".to_string());
    response
}

fn generation_error_to_response(err: anyhow::Error) -> ErrorResponse {
    super::generation_error_to_response(err)
}

/// Build the per-request prompt-cache context.
///
/// Returns `None` when the store is not installed on `state`, signalling to
/// the scheduler that no cache lookup or donate-back should run for this
/// request. When `Some`, the caller fills `options.prompt_cache_ctx` with
/// the returned value so the scheduler can compose a stable
/// [`crate::server::prompt_cache::key::PromptCacheKey`] on its own thread.
///
/// `image_data` / `audio_data` are the **resolved** multimodal byte payloads
/// (post base64-decode / file-read / URL-fetch) from
/// [`prepare_chat_request_with_cache`]. They are folded into the key via a
/// [`crate::server::prompt_cache::key::MultimodalDigest`] so a text-only prefix
/// can never collide with an image/audio one. Text-only requests pass empty
/// slices, which yields `MultimodalDigest::empty()` and a key byte-identical to
/// the pre-#124 path. Callers must therefore build the context **after**
/// preparing the request so the resolved bytes are available.
///
/// `renders` carries the request re-rendered with `add_generation_prompt =
/// false` (see [`crate::server::chat_request::PreparedChatRequest::history_prompt`])
/// and, when enabled, its system-prompt root render (#2885 Part B). They travel
/// with the context so the scheduler can capture boundary snapshots during
/// prefill for snapshot-only families (issue #1143). Pass
/// `BoundaryRenders::default()` to opt this request out.
pub(crate) fn build_prompt_cache_request_context(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
    image_data: &[Vec<u8>],
    audio_data: &[Vec<u8>],
    renders: crate::server::chat_request::BoundaryRenders<'_>,
) -> Option<PromptCacheRequestContext> {
    state.prompt_cache.as_ref()?;
    // b10621 `cache_prompt: false` opts this one request out. Returning `None`
    // here is the whole implementation, and deliberately so: the scheduler
    // reaches the store only through this context, for the lookup
    // (`try_adopt_cached_prefix`) and for the donate-back
    // (`donate_finished_sequence_cache`) alike. Withholding it therefore
    // forces a cold prefill AND leaves every entry another request might reuse
    // exactly as it was, which is the half of the contract a lookup-only
    // opt-out would miss.
    if request.resolve_cache_prompt() == Some(false) {
        return None;
    }
    let template_signature = chat_template_signature(state, live, request);
    let session_key =
        resolve_session_key(request.resolve_prompt_cache_key(), request.resolve_user()).to_string();
    // Digest the resolved multimodal payload. Empty slices (text-only) hash to
    // `MultimodalDigest::empty()`, leaving the composed key unchanged.
    let mm_digest = multimodal_digest_from_vecs(image_data, audio_data);
    Some(PromptCacheRequestContext {
        model_id: state.display_model_id().to_string(),
        // Key cache entries by the effective adapter scales (#1439) so a
        // POST /lora-adapters swap can never resurrect KV computed under a
        // different configuration. Chat requests always carry the server
        // default (the native `lora` field exists on /completion only).
        lora_id: state
            .config
            .lora_runtime
            .as_ref()
            .map(|set| crate::lora::RuntimeLoraSet::scales_digest(&set.server_scales())),
        template_sig: template_signature,
        session_key,
        mm_digest,
        history_prompt: renders.history.map(str::to_string),
        history_prefix_tokens: None,
        root_prompt: renders.root.map(str::to_string),
        root_prefix_tokens: None,
        snapshot_lineage: Default::default(),
        model_reasoning_effort: chat_model_reasoning_effort(state, live, request),
    })
}

/// The prompt-cache `template_sig` for a chat request.
///
/// Shared by [`build_prompt_cache_request_context`] and the reasoning re-echo
/// scope (issue #2110), which must key on exactly the bucket the request's
/// cache entries live in.
pub(crate) fn chat_template_signature(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
) -> String {
    // Share the kwargs resolution with `prepare_chat_request_with_cache` so the
    // digest sees the same canonicalized map as the rendering pipeline. Calling
    // the helper rather than re-deriving the merge here keeps a mapped
    // `reasoning_effort` (issue #1164) inside `template_sig`, so two requests
    // that differ only in reasoning effort land in different cache buckets
    // instead of sharing one and re-prefilling past the divergence point.
    let merged_kwargs = resolve_effective_kwargs(
        &state.chat_template,
        request,
        live.chat_template_kwargs.as_ref(),
        &request.merged_extra_body(),
    );
    let signature = template_sig(
        state.chat_template.template_source(),
        &merged_kwargs,
        request.tool_choice.as_ref(),
        request.tools.as_deref(),
        // The dimension only matters when this request actually has a trailing
        // assistant message: hashing the flag unconditionally would split every
        // bucket in the store the first time an operator passes
        // `--no-prefill-assistant`.
        state.prefill_assistant()
            && crate::server::assistant_prefill::resolve(request, true)
                .is_ok_and(|prefill| prefill.is_some()),
    );
    // A steering model's effort changes every hidden state from its first
    // steered layer on without touching the prompt (#3435), so it is part of
    // the bucket. Unchanged for every other model.
    crate::server::prompt_cache::key::fold_model_reasoning_effort(
        signature,
        chat_model_reasoning_effort(state, live, request).as_deref(),
    )
}

/// The model-side reasoning effort of a chat request (#3435), or `None` for a
/// model that does not steer by it. A level the model refuses yields `None`
/// here: request preparation refuses the same request with a 400 first.
pub(crate) fn chat_model_reasoning_effort(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
) -> Option<String> {
    crate::server::reasoning_steering::resolve_model_reasoning_effort(
        &state.chat_template,
        request,
        live.chat_template_kwargs.as_ref(),
        &request.merged_extra_body(),
    )
    .ok()
    .flatten()
}

/// Cache-key template dimension for the two raw-prompt routes (#1473).
///
/// `/v1/completions` and `/completion` take a prompt string that is never run
/// through the chat template, so there is no template source, kwargs map,
/// tool list or tool choice to digest. A fixed sentinel keeps them in their
/// own bucket: a raw prompt that happens to equal a rendered conversation
/// must not adopt that conversation's KV, because the two would diverge the
/// moment the template changed underneath them.
pub(crate) const RAW_PROMPT_TEMPLATE_SIG: &str = "mlxcel:prompt-cache:raw-prompt:v1";

/// Build the prompt-cache context for a raw-prompt route (#1473).
///
/// The sibling of [`build_prompt_cache_request_context`] for `/v1/completions`
/// and native `/completion`. Same contract, and deliberately the same single
/// seam: returning `None` is the whole implementation of a per-request
/// opt-out, because the scheduler reaches the store only through this context
/// for both the prefix lookup and the donate-back, so withholding it forces a
/// cold prefill AND leaves every entry another request might reuse untouched.
///
/// `cache_prompt` is the b10621 per-request field, `None` when the route or
/// the request did not express one. Raw-prompt routes carry no session key,
/// no multimodal payload and no history render, so the remaining key
/// dimensions are the model id and [`RAW_PROMPT_TEMPLATE_SIG`].
pub(crate) fn build_raw_prompt_cache_context(
    state: &AppState,
    cache_prompt: Option<bool>,
) -> Option<PromptCacheRequestContext> {
    state.prompt_cache.as_ref()?;
    if cache_prompt == Some(false) {
        return None;
    }
    Some(PromptCacheRequestContext {
        model_id: state.display_model_id().to_string(),
        lora_id: None,
        template_sig: RAW_PROMPT_TEMPLATE_SIG.to_string(),
        session_key: resolve_session_key(None, None).to_string(),
        mm_digest: MultimodalDigest::empty(),
        history_prompt: None,
        history_prefix_tokens: None,
        root_prompt: None,
        root_prefix_tokens: None,
        snapshot_lineage: Default::default(),
        // Raw prompts run at the model's default effort, under their own
        // sentinel bucket.
        model_reasoning_effort: None,
    })
}

/// Decode a single token ID to its text representation using the tokenizer.
pub(crate) fn decode_token(tokenizer: &MlxcelTokenizer, token_id: i32) -> String {
    tokenizer
        .decode(&[token_id as u32], false)
        .unwrap_or_default()
}

/// The `bytes` of one logprob entry: the token's own raw bytes.
///
/// A token holding part of a multi-byte character decodes to U+FFFD on its
/// own, whose UTF-8 is not what the token stands for. OpenAI reports the raw
/// bytes so a client can join the entries of a split character back into it
/// (#3801), so such a token reports its vocabulary bytes instead; every other
/// token keeps the bytes of its decoded text.
pub(crate) fn logprob_token_bytes(
    tokenizer: &MlxcelTokenizer,
    token_id: i32,
    text: &str,
) -> Vec<u8> {
    if text.contains('\u{FFFD}')
        && let Some(raw) = u32::try_from(token_id)
            .ok()
            .and_then(|id| tokenizer.token_piece_bytes(id))
    {
        return raw;
    }
    text.as_bytes().to_vec()
}

/// Convert a `TokenLogprobData` to a `TokenLogprob` response struct.
///
/// `top_k` controls how many top alternatives to include. Pass 0 to include
/// none (only the selected token's logprob will be in the response).
pub(crate) fn token_lp_to_response(
    tokenizer: &MlxcelTokenizer,
    lp: &TokenLogprobData,
    top_k: usize,
) -> TokenLogprob {
    let token_text = decode_token(tokenizer, lp.token_id);
    let bytes = logprob_token_bytes(tokenizer, lp.token_id, &token_text);

    let top_logprobs: Vec<TopLogprob> = lp
        .top_alternatives
        .iter()
        .take(top_k)
        .map(|&(alt_id, alt_lp)| {
            let alt_text = decode_token(tokenizer, alt_id);
            let alt_bytes = logprob_token_bytes(tokenizer, alt_id, &alt_text);
            TopLogprob {
                token: alt_text,
                logprob: alt_lp,
                bytes: Some(alt_bytes),
            }
        })
        .collect();

    TokenLogprob {
        token: token_text,
        logprob: lp.logprob,
        bytes: Some(bytes),
        top_logprobs,
    }
}

/// Build a `ChatLogprobs` from a list of `TokenLogprobData`.
pub(crate) fn build_chat_logprobs(
    tokenizer: &MlxcelTokenizer,
    lp_data: &[TokenLogprobData],
    top_k: usize,
) -> ChatLogprobs {
    let content = lp_data
        .iter()
        .map(|lp| token_lp_to_response(tokenizer, lp, top_k))
        .collect();
    ChatLogprobs {
        content: Some(content),
    }
}

/// Build a single-token `ChatLogprobs` for streaming chunks.
pub(crate) fn build_single_token_chat_logprobs(
    tokenizer: &MlxcelTokenizer,
    lp: &TokenLogprobData,
    top_k: usize,
) -> ChatLogprobs {
    ChatLogprobs {
        content: Some(vec![token_lp_to_response(tokenizer, lp, top_k)]),
    }
}

/// Pop the logprob entries of the positions one stream-filter step consumed,
/// in token order: `(emitted, suppressed)`.
///
/// `buffer` holds one entry per token fed to the filter and not yet consumed,
/// so popping `consumed_positions` entries keeps `logprobs.content` one entry
/// per sampled token, in order, whichever chunk each entry rides (#3801).
fn take_position_logprobs(
    buffer: &mut std::collections::VecDeque<Option<TokenLogprobData>>,
    emit: &FilterOutput,
) -> (Vec<TokenLogprobData>, Vec<Option<TokenLogprobData>>) {
    let suppressed = emit.suppressed_positions.min(emit.consumed_positions);
    let emitted = emit.consumed_positions - suppressed;
    let emitted_lp = (0..emitted)
        .filter_map(|_| buffer.pop_front().flatten())
        .collect();
    let suppressed_lp = (0..suppressed)
        .map(|_| buffer.pop_front().flatten())
        .collect();
    (emitted_lp, suppressed_lp)
}

/// POST /v1/chat/completions
pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let request = match super::parse_json_request(request) {
        Ok(request) => request,
        Err(error) => return error.into_response(),
    };
    if let Some(response) = super::chat_not_available(&state) {
        return response.into_response();
    }

    let stream_owner = super::stream::request_stream_owner(&state, &headers);
    let conversation_id = request
        .stream
        .then(|| super::stream::conversation_id_from_headers(&headers))
        .flatten();
    let pending_stream = conversation_id
        .as_deref()
        .map(|id| state.stream_sessions.reserve(id, stream_owner.clone()));

    match PendingStream::run(
        pending_stream.as_ref(),
        chat_completion_request(
            &state,
            &headers,
            request,
            stream_owner,
            pending_stream.as_ref(),
        ),
    )
    .await
    {
        Ok(response) => response,
        Err(error) => generation_error_to_response(error).into_response(),
    }
}

async fn chat_completion_request(
    state: &AppState,
    headers: &HeaderMap,
    mut request: ChatCompletionRequest,
    stream_owner: StreamOwner,
    pending_stream: Option<&PendingStream<'_>>,
) -> Response {
    // The validation prefix and the per-request constraints are shared with
    // the in-process server `mlxcel run` drives (issue #2173).
    let super::chat_generation::ChatAdmission {
        live,
        mut budget_override,
        structured,
    } = match super::chat_generation::admit_chat_request(state, &mut request).await {
        Ok(admission) => admission,
        Err(response) => return response.into_response(),
    };

    let mut prepared = match super::chat_compaction::prepare_chat_compaction(
        state,
        &live,
        &mut request,
        &mut budget_override,
        None,
    )
    .await
    {
        Ok((prepared, _)) => prepared,
        Err(error) => return error.into_response(),
    };

    let priority = parse_priority_header(headers);
    let mut retried_media = false;
    loop {
        let check = prepared.expanded_prompt_check.clone();
        let response = if request.stream {
            stream_chat_completion(
                state.clone(),
                live.clone(),
                &request,
                priority,
                budget_override,
                structured.clone(),
                stream_owner.clone(),
                pending_stream,
                prepared,
            )
            .await
        } else {
            non_stream_chat_completion(
                state.clone(),
                live.clone(),
                &request,
                priority,
                budget_override,
                structured.clone(),
                Some(prepared),
            )
            .await
            .into_response()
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
            &mut request,
            &mut budget_override,
            None,
            &check,
            before,
        )
        .await
        {
            Ok((prompt, _)) => prepared = prompt,
            Err(error) => return error.into_response(),
        }
    }
}

/// The per-request structured-output constraint, shared with the scheduler.
pub(crate) type SharedConstraint = std::sync::Arc<std::sync::Mutex<StructuredOutputConstraint>>;

/// Build the structured-output constraint for a chat-shaped request on the
/// blocking pool: the `response_format` schema when the request carries one,
/// otherwise the forced tool-call grammar (#1319) when `tool_choice` is
/// `"required"` or a named function and the loaded template's tool format is
/// grammar-capable. `Ok(None)` leaves generation unconstrained.
///
/// Shared by the chat-completions, Responses and Anthropic Messages routes so
/// every surface that feeds a `ChatCompletionRequest` enforces the same
/// `tool_choice` semantics. Callers run [`validate_chat_tool_inputs`] first;
/// that is what rejects the `response_format` + forced-tool combination, so
/// here `response_format` simply takes precedence if both are present.
///
/// A `response_format` that fails to compile is the client's own error and is
/// returned as a 400. A forced tool-call grammar that fails is not: the client
/// asked for a tool call, not for a grammar, and the grammar is this server's
/// way of delivering one. Tool schemas that llguidance cannot express (a
/// `$ref` it will not follow, a nesting depth past its limits, a set of tools
/// whose combined grammar exceeds the size cap) therefore fall back to the
/// instruction-only enforcement every non-grammar-capable template already
/// gets, with a `warn` naming the reason, instead of failing a request that
/// worked before the choice was enforced at all.
pub(crate) async fn build_chat_constraint(
    state: &AppState,
    request: &ChatCompletionRequest,
) -> Result<Option<SharedConstraint>, ErrorResponse> {
    let tokenizer = state.tokenizer.clone();
    let response_format = request.response_format.clone();
    let forced_grammar = forced_tool_choice_grammar(&state.chat_template, &tokenizer, request);
    match tokio::task::spawn_blocking(move || {
        if let Some(constraint) =
            build_constraint_from_response_format(tokenizer.as_ref(), response_format.as_ref())?
        {
            return Ok(Some(constraint));
        }
        let Some(lark) = forced_grammar else {
            return Ok(None);
        };
        Ok(forced_constraint_or_instruction_only(
            tokenizer.as_ref(),
            &lark,
        ))
    })
    .await
    {
        Ok(Ok(opt)) => Ok(opt),
        Ok(Err(err)) => Err(structured_error_to_response(err)),
        Err(join_err) => {
            tracing::error!("structured-output build task panicked: {join_err}");
            Err(ErrorResponse::new(
                "structured-output preparation failed",
                "server_error",
            ))
        }
    }
}

/// Compile a forced tool-call grammar, degrading to instruction-only
/// enforcement when it does not compile (#1319).
///
/// Split out of [`build_chat_constraint`] so the fallback is exercised without
/// standing up an [`AppState`]. Returning `None` here is the same answer a
/// non-grammar-capable template gives, so the request proceeds with the
/// injected prompt instruction and the narrowed tool list.
fn forced_constraint_or_instruction_only(
    tokenizer: &MlxcelTokenizer,
    lark: &str,
) -> Option<SharedConstraint> {
    match build_lark_constraint(tokenizer, lark) {
        Ok(constraint) => Some(constraint),
        Err(err) => {
            tracing::warn!(
                target: "mlxcel::tool_calls",
                error = %err,
                "forced tool_choice grammar did not compile from the declared tool schemas; \
                 falling back to prompt-instruction enforcement"
            );
            None
        }
    }
}

/// The Lark grammar a forced `tool_choice` compiles to for this request
/// (#1319), or `None` when nothing is to be forced: `auto` / `none` / absent,
/// a template whose tool format has no fixed JSON wrapper (those get the
/// prompt instruction and tool narrowing only), or no declared tools.
///
/// The wrapper markers are resolved against the loaded tokenizer so a marker
/// it carries as a special token (Qwen's `<tool_call>`) is referenced by id in
/// the grammar; see [`tool_calls::special_token_id`].
pub(crate) fn forced_tool_choice_grammar(
    chat_template: &ChatTemplateProcessor,
    tokenizer: &MlxcelTokenizer,
    request: &ChatCompletionRequest,
) -> Option<String> {
    let choice = request
        .tool_choice
        .as_ref()
        .filter(|choice| choice.is_forced())?;
    let format = chat_template.forced_tool_call_format()?;
    let tools = request.tools.as_deref()?;
    let grammar = tool_calls::tool_choice_grammar_with(format, tools, choice, |text| {
        tool_calls::special_token_id(tokenizer, text)
    });
    if grammar.is_some() {
        tracing::debug!(
            target: "mlxcel::tool_calls",
            format = %format,
            tool_choice = choice.mode(),
            function = choice.specific_function().unwrap_or("-"),
            "forcing the tool call through a grammar constraint"
        );
    }
    grammar
}

/// Whether a parsed tool call matches a forced named `tool_choice` filter
/// (#1319). `None` means every call matches (the `"required"` case, or no
/// forced choice at all); `Some(name)` restricts matches to that one function
/// name, mirroring the named-function contract [`ToolChoice::validate`]
/// enforces at the request boundary.
fn tool_call_matches_choice(call_name: &str, specific_function: Option<&str>) -> bool {
    specific_function.is_none_or(|name| call_name == name)
}

/// Count of parsed tool calls that pass the forced-choice filter and would
/// therefore reach the client as tool-call deltas (#1319).
///
/// Split out of [`stream_chat_completion`]'s end-of-stream block so the "did a
/// call actually reach the client" gate on `finish_reason` is a plain,
/// testable function instead of a counter that only exists inside the
/// streaming task's `spawn_blocking` closure. `finish_reason` may claim
/// `"tool_calls"` only when this is greater than zero: a named filter that
/// drops every parsed call must not report a call the client never saw.
fn count_tool_calls_reaching_client(
    calls: &[tool_calls::ParsedToolCall],
    specific_function: Option<&str>,
) -> usize {
    calls
        .iter()
        .filter(|call| tool_call_matches_choice(&call.name, specific_function))
        .count()
}

/// Log a forced `tool_choice` (#1319) that finished without a usable call.
///
/// Only the grammar-capable formats can guarantee a call; on every other
/// template the injected instruction is advisory, and a grammar-forced
/// generation can still be cut off by `max_tokens`. So this is a warning, not
/// an error, and `finish_reason` stays whatever the model produced.
fn warn_unmet_tool_choice(
    tool_choice: Option<&ToolChoice>,
    forced_format: Option<ToolCallFormat>,
    finish_reason: &str,
) {
    let Some(choice) = tool_choice.filter(|choice| choice.is_forced()) else {
        return;
    };
    tracing::warn!(
        target: "mlxcel::tool_calls",
        tool_choice = choice.mode(),
        function = choice.specific_function().unwrap_or("-"),
        grammar_format = forced_format.map_or("none", ToolCallFormat::as_str),
        finish_reason,
        "forced tool_choice produced no tool call; the response carries the model's plain output"
    );
}

/// Extract the `X-Priority` header value, defaulting to `Normal`.
pub(crate) fn parse_priority_header(headers: &HeaderMap) -> RequestPriority {
    headers
        .get("x-priority")
        .and_then(|v| v.to_str().ok())
        .and_then(RequestPriority::from_header)
        .unwrap_or_default()
}

/// `pub(crate)` so the b10621 transcription-compatibility route can dispatch
/// through the same chat pipeline upstream's own handler does, without a JSON
/// round-trip: it returns the typed `ChatCompletionResponse` (issue #1446).
pub(crate) async fn non_stream_chat_completion(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: &ChatCompletionRequest,
    priority: RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
    prepared: Option<crate::server::chat_request::PreparedChatRequest>,
) -> Result<Json<ChatCompletionResponse>, ErrorResponse> {
    // Queue-depth admission control: reject when prefill queue is full
    if prepared.is_none() && !state.can_accept_request() {
        return Err(ErrorResponse::service_unavailable(
            "All slots are busy. Please try again later.",
        ));
    }

    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let model_id = state.display_model_id().to_string();

    // Rendering and option building are shared with the streaming path and
    // the in-process server (issue #2173).
    let admission = super::chat_generation::ChatAdmission {
        live: live.clone(),
        budget_override,
        structured,
    };
    let super::chat_generation::ChatGeneration {
        render_request,
        echo_scope,
        prepared,
        options,
        warmup_ctx,
        primed_open_thinking,
        echo_prefill,
        ..
    } = super::chat_generation::prepare_chat_generation(
        &state, request, priority, admission, prepared,
    )
    .await?;
    let prompt_cache_enabled = state.prompt_cache.is_some();

    // Generate (blocking call handled by model provider's worker thread).
    // forward resolved video paths alongside images and audio.
    // For non-video models the route guard above already rejected the
    // request, so `prepared.videos` is always empty here unless the
    // model supports video.
    // Slot accounting (#1440): ties this request to a numbered slot for
    // GET /slots. Taken before `options` moves into the provider call.
    let slot = state.slots.begin(
        &prepared.prompt,
        super::slots::slot_params_json(&options, false),
        Some(options.max_tokens as i64),
    );
    // b10621 `echo` (#1470): `echo_prefill` (resolved with the render above)
    // leads the response; prepending it to the generated text feeds the
    // identical string through tool-call parsing, the reasoning split and the
    // `--reasoning-format` placement.
    let mut result = state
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
        )
        .map_err(generation_error_to_response)?;

    if let Some(prefill) = echo_prefill.as_deref() {
        result.text.insert_str(0, prefill);
    }

    // Structured Florence-2 task output (issue #1073): produced only by the
    // seq2seq worker, `None` for every other family. Attached below as the
    // assistant message's `florence2_result` extension field, next to the
    // human-readable `content` that carries the same answer as text.
    let florence2_result = result.structured_output.take();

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

    // Build logprobs for the response if requested
    let logprobs = result.logprobs.as_deref().and_then(|lp_data| {
        if lp_data.is_empty() {
            None
        } else {
            Some(build_chat_logprobs(
                &state.tokenizer,
                lp_data,
                request.top_logprobs.unwrap_or(0) as usize,
            ))
        }
    });

    let cached_tokens = result.cached_tokens;
    // The b10621 `timings` block for this request (#1314), or `None` when no
    // drafter served it. Built here because `result.text` is moved into one of
    // the response shapes below, so every return path needs the block resolved
    // before that happens.
    let timings = crate::server::types::native_completion::chat_timings(&result);

    // b10621 `--skip-chat-parsing` (issue #1447): force a pure content parser.
    // Everything the model emitted goes to `content` verbatim, reasoning and
    // tool-call syntax included, and no `reasoning_content` or `tool_calls` is
    // produced. Placed before every other shaping step so nothing downstream
    // can re-introduce a parser.
    if state.config.skip_chat_parsing {
        return Ok(Json(
            ChatCompletionResponse::new_with_logprobs(
                request_id,
                model_id,
                result.text,
                result.prompt_tokens,
                result.completion_tokens,
                Some(result.finish_reason),
                logprobs,
            )
            .with_cached_tokens(cached_tokens, prompt_cache_enabled)
            .with_florence2_result(florence2_result)
            .with_timings(timings.clone()),
        ));
    }

    // Where the thoughts end up: b10621 `--reasoning-format`
    // (`LLAMA_ARG_THINK`). mlxcel's historical behavior is `deepseek`, which is
    // also what `auto` resolves to here; `none` and `deepseek-legacy` keep the
    // thinking block in `content`.
    let reasoning_format = state.config.reasoning_format;
    let reasoning_alias_field = state.config.reasoning_alias_field;

    // GLM-4.1V-Thinking's `<answer>` wrapper, stripped only for a tokenizer
    // that defines it, exactly as the streaming filter does (#2394).
    let answer_wrapper = tool_calls::answer_wrapper_enabled(&state.tokenizer);

    // Qwen4 (#3796): a thinking marker the reply spells with ordinary pieces
    // is text, as the reference's id-based split keeps it; only the control
    // tokens open and close the reasoning block. The shaping below matches
    // marker text, so it reads a masked reply and its outputs are unmasked.
    let shaping = crate::server::qwen4_output_markers::ShapingText::new(
        crate::server::qwen4_output_markers::ThinkControls::for_state(&state).as_ref(),
        &state.tokenizer,
        &result.generated_token_ids,
        &result.text,
        echo_prefill.as_deref().map_or(0, str::len),
        matches!(
            result.stop_kind,
            crate::server::model_provider::StopKind::Word(_)
        ),
    );

    // Try to parse tool calls from the output
    if tool_calls::should_parse_tool_calls(request) {
        let complete_prefix =
            tool_calls::inkling_output_at_limit(&shaping.text, &result.finish_reason);
        let parse_text = complete_prefix.unwrap_or(&shaping.text);
        let (mut shaped, mut parsed) = {
            let _scope = shaping.parse_scope();
            shape_tool_chat_reply(
                parse_text,
                request.tools.as_deref(),
                primed_open_thinking,
                answer_wrapper,
                reasoning_format,
            )
        };
        shaping.unmask_shaped(&mut shaped);
        shaping.unmask_parsed(&mut parsed);
        if parsed.failed(&result.finish_reason) {
            return Err(tool_call_parse_error(&parsed.errors[0]));
        }
        let tool_call_responses = tool_calls::build_tool_call_responses(&parsed, request);
        if !tool_call_responses.is_empty() {
            let mut response = ChatCompletionResponse::new_with_tool_calls(
                request_id,
                model_id,
                shaped.content,
                tool_call_responses,
                result.prompt_tokens,
                result.completion_tokens,
                logprobs,
            )
            .with_cached_tokens(cached_tokens, prompt_cache_enabled)
            .with_reasoning_content_alias_field(shaped.reasoning_content, reasoning_alias_field)
            .with_timings(timings.clone());
            if result.finish_reason == "length" {
                response.choices[0].finish_reason = Some(result.finish_reason);
            }
            return Ok(Json(response));
        }

        // A forced tool_choice that ends here was not satisfied (#1319): either
        // the template is instruction-only, or the named filter above dropped
        // every call. Say so in the log; the client still gets the output.
        warn_unmet_tool_choice(
            request.tool_choice.as_ref(),
            state.chat_template.forced_tool_call_format(),
            &result.finish_reason,
        );

        crate::server::reasoning_echo::record_reply(
            &state,
            echo_scope.as_ref(),
            &request.messages,
            &shaped.content,
            shaped.reasoning_content.as_deref(),
        );
        let reasoning_only = log_if_reasoning_only(
            &result.text,
            &shaped.content,
            shaped.reasoning_content.as_deref(),
            result.completion_tokens,
            &result.finish_reason,
        );
        return Ok(Json(
            ChatCompletionResponse::new_with_logprobs(
                request_id,
                model_id,
                shaped.content,
                result.prompt_tokens,
                result.completion_tokens,
                Some(result.finish_reason),
                logprobs,
            )
            .with_cached_tokens(cached_tokens, prompt_cache_enabled)
            .with_reasoning_content_alias_field(shaped.reasoning_content, reasoning_alias_field)
            .with_florence2_result(florence2_result)
            .with_reasoning_only(reasoning_only)
            .with_timings(timings.clone()),
        ));
    }

    // The no-tools reply shaping, shared with the disaggregated router's
    // non-stream chat reply so both return the same bytes (#2715).
    let (mut cleaned_text, mut shaped) = plain_chat_reply(
        &shaping.text,
        primed_open_thinking,
        answer_wrapper,
        reasoning_format,
    );
    shaping.unmask_in_place(&mut cleaned_text);
    shaping.unmask_shaped(&mut shaped);

    // Record the reply's reasoning first (issue #2110), then warm the next
    // turn's history prefix in the background (issue #1144). The warm-up
    // renders what the next turn will render: this turn's filled request plus
    // the reply, carrying its reasoning exactly when the store kept it for the
    // follow-up's own fill (#2118). Only the plain chat path warms: a
    // tool-calling turn is echoed back as a tool result rather than as
    // assistant content, so the reply text is not a reliable guess at the next
    // prompt there.
    let stored = crate::server::reasoning_echo::record_reply(
        &state,
        echo_scope.as_ref(),
        &request.messages,
        &shaped.content,
        shaped.reasoning_content.as_deref(),
    );
    if let Some(ref ctx) = warmup_ctx {
        let reply_reasoning = shaped.reasoning_content.as_deref().filter(|_| stored);
        submit_next_turn_warmup(
            &state,
            &live,
            &render_request,
            ctx,
            &cleaned_text,
            reply_reasoning,
        );
    }

    let reasoning_only = log_if_reasoning_only(
        &result.text,
        &shaped.content,
        shaped.reasoning_content.as_deref(),
        result.completion_tokens,
        &result.finish_reason,
    );

    Ok(Json(
        ChatCompletionResponse::new_with_logprobs(
            request_id,
            model_id,
            shaped.content,
            result.prompt_tokens,
            result.completion_tokens,
            Some(result.finish_reason),
            logprobs,
        )
        .with_cached_tokens(cached_tokens, prompt_cache_enabled)
        .with_reasoning_content_alias_field(shaped.reasoning_content, reasoning_alias_field)
        .with_florence2_result(florence2_result)
        .with_reasoning_only(reasoning_only)
        .with_timings(timings.clone()),
    ))
}

/// Submit a background prompt-cache warm-up for the next turn (issue #1144).
///
/// Called after a healthy completion, once the reply text the client will echo
/// back is known. Renders the next turn's history prefix, tokenizes it, and
/// hands it to the worker; every step is best-effort and a failure at any point
/// simply leaves the conversation with its #1143 boundary snapshot, which is
/// still a hit on the next turn.
///
/// `ctx` is the same prompt-cache context the request carried, so the warm-up
/// lands in the bucket the next turn will look in. `request` is the request as
/// it was rendered (with any re-injected reasoning, #2110), and
/// `reply_reasoning` is the reply's reasoning when the re-echo store kept it,
/// so the probes render the reply the way a content-only follow-up will after
/// its own fill (#2118).
pub(crate) fn submit_next_turn_warmup(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
    ctx: &PromptCacheRequestContext,
    reply: &str,
    reply_reasoning: Option<&str>,
) {
    if state.prompt_cache.is_none()
        || crate::server::prompt_cache::boundary_snapshot_disabled()
        || crate::server::prompt_cache::cache_warmup_disabled()
    {
        return;
    }
    // Kimi K3 opts out for the same reason it opts out of the #1143 boundary
    // snapshot: it has no Jinja template, so `render_next_turn_history` would
    // fall through to the generic `User:/Assistant:` form and tokenize that
    // text, producing a warm-up prefix no XTML request can ever match. The
    // entry is unreachable rather than wrong (`PromptCacheKey` carries
    // `token_prefix_hash`), but it costs a background prefill per completion,
    // and it is the one path that would put user-derived text back through the
    // special-matching `encode` this family renders ids to avoid.
    if state.chat_template.kimi_k3().is_some() {
        return;
    }
    // Qwen4 opts out only for the requests its data-segment path handles: a
    // control spelling in message text makes the follow-up's ids final, and
    // the flat-tokenized warm-up probe would turn that spelling into protocol
    // tokens, so the entry can never match (issue #3767).
    if crate::server::chat_request::qwen4_warmup_never_matches(
        &state.chat_template,
        request,
        reply,
        reply_reasoning,
    ) {
        return;
    }
    let Some(history) = crate::server::chat_request::render_next_turn_history(
        &state.chat_template,
        request,
        live.chat_template_kwargs.as_ref(),
        reply,
        reply_reasoning,
    ) else {
        return;
    };
    let tokenize = |text: &str| {
        crate::server::model_provider::tokenize_prompt_for_generation(&state.tokenizer, text).ok()
    };
    let (Some(probe_a), Some(probe_b)) = (tokenize(&history.probe_a), tokenize(&history.probe_b))
    else {
        return;
    };
    // Keep only the head both renders agree on. `probe` is a real generation
    // prompt for a hypothetical next turn, so the agreeing head is precisely
    // what any next turn reproduces: everything past it depends on how the
    // template renders the turn that follows, which this request cannot know.
    let Some(keep) = crate::server::chat_request::clip_warmup_target(&probe_a, &probe_b) else {
        return;
    };
    let tokens: Vec<i32> = probe_a[..keep].to_vec();
    tracing::debug!(
        probe = probe_a.len(),
        kept = tokens.len(),
        "prompt-cache warm-up submitted"
    );
    let mut warm_ctx = ctx.clone();
    // The vector travels as the job payload; the context only carries key
    // identity from here on.
    warm_ctx.history_prompt = None;
    warm_ctx.history_prefix_tokens = None;
    warm_ctx.root_prompt = None;
    warm_ctx.root_prefix_tokens = None;
    state
        .model_provider
        .submit_prompt_cache_warmup(tokens, warm_ctx);
}

/// Per-request streaming callback state (issue #633).
///
/// Collapses the three previously-separate `Arc<Mutex<…>>` values (tool-call
/// accumulator, logprobs buffer, stream filter) into a single lock. The
/// streaming callback runs on one blocking thread and the post-generation flush
/// runs on that same thread afterwards, so the lock exists only to satisfy the
/// `Send` bound on the `spawn_blocking` closure (an `Arc<RefCell<…>>` would not
/// be `Send`); it is never contended. Combining them turns three lock/unlock
/// pairs per token into one.
struct StreamCallbackState {
    /// Raw generated text accumulated for end-of-stream tool-call parsing. Only
    /// appended to when tool-call parsing is enabled.
    accumulated: String,
    /// Byte ranges of `accumulated` that a Qwen4 thinking control token
    /// produced (#3796), so the final parse treats every other spelled
    /// marker as text.
    accumulated_controls: Vec<std::ops::Range<usize>>,
    /// The Qwen4 thinking control ids, `None` for every other model (and for
    /// a request whose stop strings could hold a marker back).
    think_controls: Option<crate::server::qwen4_output_markers::ThinkControls>,
    /// User-facing content accumulated for the post-completion prompt-cache
    /// warm-up (issue #1144). This is the filtered `delta.content` stream, not
    /// the raw generation, because it is what the client receives and therefore
    /// what it echoes back as the assistant turn. Only appended to when a
    /// warm-up is actually possible for this request.
    warmup_content: String,
    /// Every `delta.content` fragment and every `delta.reasoning_content`
    /// fragment, in order, for the reasoning re-echo store (issue #2110). Only
    /// appended to when the request has an echo scope.
    echo_content: String,
    echo_reasoning: String,
    /// Stream filter that splits reasoning/content and strips structural tokens.
    stream_filter: StreamFilter,
    /// Per-`feed()` logprob buffer, drained in lockstep with the filter's
    /// consumed/suppressed positions. Only used when logprobs are enabled.
    lp_buffer: std::collections::VecDeque<Option<TokenLogprobData>>,
    /// Thinking-delimiter echo for `--reasoning-format none` /
    /// `deepseek-legacy` (#1470).
    thinking_echo: ThinkingDelimiterEcho,
    /// Whether any non-empty text has reached `delta.content` yet, anywhere in
    /// this stream: the main per-token loop, the thinking-delimiter echo
    /// branches under `--reasoning-format none` / `deepseek-legacy`, and the
    /// end-of-stream `remaining` flush. Read at finish time to decide
    /// [`ChatCompletionChunk::with_reasoning_only`] — a stream that produced
    /// tokens but never set this leaves the client with an empty `content`
    /// and no signal that nothing else is coming (see
    /// [`log_if_reasoning_only`] for the non-streaming counterpart).
    saw_content: bool,
    /// Whether any non-empty text has reached `delta.reasoning_content` yet,
    /// tracked exactly like `saw_content` over the same finalized chunk batch.
    /// Read at finish time so `reasoning_only` can assert where the output
    /// went, not merely that `delta.content` stayed empty: a tool-calling
    /// stream and a structural-marker-only stream both leave `content` empty
    /// without any reasoning having happened.
    saw_reasoning_content: bool,
    /// Incremental tool-call argument streaming (#2396). `Some` only when
    /// tool calls are parsed for this request.
    tool_stream: Option<super::tool_call_stream::ChatToolCallStream>,
}

/// Re-emits the literal thinking delimiters into `delta.content` under
/// `--reasoning-format none` and `deepseek-legacy` (#1470).
///
/// Both placements keep the thoughts in `message.content` **with their tags**,
/// and the non-streaming path rebuilds `{open}{thoughts}{close}{answer}` from
/// the raw text. The streaming path has no raw text: [`StreamFilter`] consumes
/// a delimiter as it matches it, and a generation prompt that primed the block
/// open means no open marker is ever generated at all. This carries the two
/// halves of that problem: the marker the filter reports for the delimiters it
/// did match, and the family resolved from the primed close marker for the
/// open it will never see.
pub(crate) struct ThinkingDelimiterEcho {
    /// The canonical open marker to synthesize before the first reasoning
    /// fragment when the prompt primed the block open; `None` when it did not,
    /// in which case the model generates its own open marker and the filter
    /// reports it.
    primed_open: Option<&'static str>,
    /// Whether an open marker has already reached `delta.content`, so a second
    /// `<think>` inside one generation cannot double it.
    opened: bool,
}

impl ThinkingDelimiterEcho {
    /// `primed_close` is [`primed_open_thinking_close_marker`] for this
    /// request's prompt.
    pub(crate) fn new(primed_close: Option<&str>) -> Self {
        Self {
            primed_open: primed_close
                .and_then(tool_calls::thinking_marker_pair_for_close)
                .map(|(open, _)| open),
            opened: false,
        }
    }

    /// The open marker to write ahead of this call's reasoning text, if any.
    pub(crate) fn open(&mut self, emit: &FilterOutput) -> Option<&'static str> {
        if self.opened {
            return None;
        }
        if let Some(open) = emit.thinking_open {
            self.opened = true;
            return Some(open);
        }
        // Primed case: the block was opened by the prompt, so the first
        // reasoning fragment is where the marker belongs.
        if emit.reasoning.is_some()
            && let Some(open) = self.primed_open
        {
            self.opened = true;
            return Some(open);
        }
        None
    }

    /// The close marker to write after this call's reasoning text, if any.
    /// Independent of there being reasoning text: a close marker can arrive on
    /// its own fragment.
    pub(crate) fn close(&self, emit: &FilterOutput) -> Option<&'static str> {
        emit.thinking_close
    }

    /// The `delta.content` text that carries this call's thoughts under
    /// `--reasoning-format none` / `deepseek-legacy`: the open marker, the
    /// reasoning, the close marker, and the newlines the filter trimmed after
    /// it, in that order. `None` when there is nothing to write.
    ///
    /// Thoughts reach content only inside a delimited block, one whose open
    /// marker was echoed (generated or primed). The non-streaming
    /// `content_with_thinking_block` rebuilds the block only for a family with
    /// a marker pair, so a family without one keeps the answer alone on both
    /// paths. Decision for gpt-oss Harmony (#2464): it has no canonical
    /// thinking-marker pair, so under `none` its `analysis` channel is not
    /// rendered into content and the reply is the answer only, as the
    /// non-streamed reply already was.
    pub(crate) fn thoughts_in_content(&mut self, emit: &FilterOutput) -> Option<String> {
        let mut text = String::new();
        if let Some(open) = self.open(emit) {
            text.push_str(open);
        }
        if self.opened
            && let Some(reasoning) = emit.reasoning.as_deref()
        {
            text.push_str(reasoning);
        }
        if let Some(close) = self.close(emit) {
            text.push_str(close);
        }
        if let Some(gap) = emit.post_thinking_gap.as_deref() {
            text.push_str(gap);
        }
        (!text.is_empty()).then_some(text)
    }
}

/// Resumable-stream request context (#1444): the `X-Conversation-Id` value,
/// if any, and the API-key identity that owns the session and the
/// completion-control entry.
pub(crate) struct ResumableStreamContext {
    pub(crate) conversation_id: Option<String>,
    pub(crate) owner: crate::server::stream_session::StreamOwner,
}

/// Stream one ASR completion as b10621's transcript events (issue #1446).
///
/// b10621's transcription route is a translation layer over
/// `/v1/chat/completions`, so its streamed response is the same generation as
/// the chat stream with a different envelope: one `transcript.text.delta` per
/// decoded token, then `transcript.text.done` carrying the whole transcript
/// and the usage block, then `data: [DONE]`. mlxcel used to run the
/// non-streaming completion and emit the finished transcript as a single
/// delta, which matched the frame shapes but not the delivery granularity.
///
/// This is deliberately not [`stream_chat_completion`] with a different
/// serializer. That function owns tool-call accumulation, logprob alignment,
/// reasoning placement, resumable sessions and completion control, none of
/// which a transcript event can carry. What the two share is the part that
/// matters for equality with the non-streaming answer: the same request
/// preparation, the same generate options, and the same [`StreamFilter`], so
/// the concatenated deltas are the text `non_stream_chat_completion` would
/// have returned rather than the raw token stream with the model's structural
/// and thinking tokens left in.
pub(crate) async fn stream_asr_completion(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: ChatCompletionRequest,
    priority: RequestPriority,
) -> Response {
    use super::transcription_compat::{
        AsrUsage, transcription_delta_event, transcription_done_event,
    };

    if !state.can_accept_request() {
        return ErrorResponse::service_unavailable("All slots are busy. Please try again later.")
            .into_response();
    }

    let prompt_cache_enabled = state.prompt_cache.is_some();
    let mut prepared = match prepare_chat_request_with_cache_and_video_allowlist(
        &state.chat_template,
        &request,
        live.chat_template_kwargs.as_ref(),
        prompt_cache_enabled,
        state.history_boundary_render(),
        state.prefill_assistant(),
        &state.thinking_markers,
        &state.video_dir_allowlist,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(err) => {
            return ErrorResponse::new(err.to_string(), "invalid_request_error").into_response();
        }
    };
    let prompt_cache_ctx = build_prompt_cache_request_context(
        &state,
        &live,
        &request,
        &prepared.image_data,
        &prepared.audio_data,
        prepared.boundary_renders(),
    );
    let primed_open_thinking =
        is_prompt_primed_open_thinking(&state.thinking_markers, &prepared.prompt);
    // An ASR request carries no tools and no grammar, so the loop-detection
    // amplifier is off for the same reason it is off for a plain completion.
    let mut options =
        build_generate_options_with_live(&request.params, &state.config, &live, false);
    options.priority = priority;
    options.prompt_cache_ctx = prompt_cache_ctx;
    options.image_soft_tokens = prepared.image_soft_tokens;
    // The model-side reasoning effort (#3435); `None` unless the model steers.
    options.model_reasoning_effort = prepared.model_reasoning_effort.clone();
    // A native chat renderer (Kimi K3's XTML format, #1338) produced the
    // prompt as token ids. Handing them to the provider is what keeps the
    // rendered structure intact: re-tokenizing `prepared.prompt` would have to
    // re-recognize control-token spellings, which is the injection surface the
    // native renderer closes. `None` for every template-rendered request.
    options.pre_rendered_prompt_tokens = prepared.prompt_token_ids.take();
    options.thinking_enter_block_on_start = primed_open_thinking;
    options.thinking_primed_close =
        primed_open_thinking_close_marker(&state.thinking_markers, &prepared.prompt);

    let queue_reservation = match state.model_provider.reserve_single_stream_queue_slot() {
        Ok(reservation) => reservation,
        Err(err) => return generation_error_to_response(err).into_response(),
    };

    // A transcript stream is not resumable: b10621 mounts no conversation id
    // on this route, so there is no session to tee into.
    let (events, stream, cancelled, keepalive) =
        sse_channel_resumable(100, state.config.sse_ping_interval, None);

    let skip_chat_parsing = state.config.skip_chat_parsing;
    let token_events = events.clone();

    let admission =
        crate::server::model_provider::AdmissionWaiter::arm(&mut options, cancelled.clone());

    tokio::task::spawn_blocking(move || {
        let slot = state.slots.begin(
            &prepared.prompt,
            super::slots::slot_params_json(&options, true),
            Some(options.max_tokens as i64),
        );
        let filter = std::sync::Mutex::new(if primed_open_thinking {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        });
        // The transcript as the client will have seen it, assembled from the
        // deltas actually sent so the terminal `done` event cannot disagree
        // with their concatenation.
        let transcript = std::sync::Mutex::new(String::new());

        let emit = |text: &str| {
            if text.is_empty() {
                return;
            }
            if let Ok(mut acc) = transcript.lock() {
                acc.push_str(text);
            }
            let _ = token_events.json(&transcription_delta_event(text));
        };

        let result = state
            .model_provider
            .generate_streaming_with_logprobs_cancellable_videos_declared_reserved_with_prefill(
                prepared.prompt,
                options,
                prepared.image_data,
                prepared.audio_data,
                prepared.videos,
                prepared.media,
                queue_reservation,
                cancelled,
                |token, _lp_data| {
                    slot.on_token(&token);
                    // `--skip-chat-parsing` (#1447) turns every parser off on
                    // this surface too, so the token goes out verbatim.
                    if skip_chat_parsing {
                        emit(&token);
                        return;
                    }
                    // Only `content` is transcript: a reasoning fragment is
                    // the model's scratchpad, which the non-streaming answer
                    // does not put in `content` either.
                    let piece = match filter.lock() {
                        Ok(mut f) => f.feed(&token).content,
                        Err(_) => return,
                    };
                    if let Some(text) = piece {
                        emit(&text);
                    }
                },
                |stats| {
                    slot.on_prefill_progress(
                        stats.prompt_tokens,
                        stats.cached_tokens,
                        stats.processed,
                    );
                },
            );

        // Whatever the filter was still holding for delimiter matching.
        if !skip_chat_parsing
            && let Ok(mut f) = filter.lock()
            && let Some(text) = f.flush().content
        {
            drop(f);
            emit(&text);
        }

        match result {
            Ok(r) => {
                slot.finish(
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.completion_tokens,
                    &r.text,
                );
                state.metrics.record_request(
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.generation_time_ms,
                );
                let usage = AsrUsage {
                    input_tokens: r.prompt_tokens as u32,
                    output_tokens: r.completion_tokens as u32,
                    cached_tokens: r.cached_tokens as u32,
                };
                let text = transcript
                    .lock()
                    .map(|acc| acc.clone())
                    .unwrap_or_else(|_| r.text.clone());
                let _ = events.json(&transcription_done_event(&text, usage));
            }
            Err(err) => {
                // The stream is already open, so the failure has to travel as
                // a frame. Upstream shapes an in-stream failure as an `error`
                // object on the event stream, before its own terminator.
                let _ = events.json(&serde_json::json!({
                    "error": { "message": err.to_string(), "type": "server_error" }
                }));
            }
        }
        events.done();
    });

    if let Err(error) = admission.wait().await {
        return generation_error_to_response(error).into_response();
    }

    sse_response(stream, keepalive)
}

async fn stream_chat_completion(
    state: AppState,
    live: std::sync::Arc<LiveSettings>,
    request: &ChatCompletionRequest,
    priority: RequestPriority,
    budget_override: ReasoningBudgetOverride,
    structured: Option<
        std::sync::Arc<std::sync::Mutex<crate::server::structured::StructuredOutputConstraint>>,
    >,
    stream_owner: crate::server::stream_session::StreamOwner,
    pending_stream: Option<&PendingStream<'_>>,
    prepared: crate::server::chat_request::PreparedChatRequest,
) -> Response {
    let request_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let model_id = state.display_model_id().to_string();
    let prompt_cache_enabled = state.prompt_cache.is_some();
    // Rendering and option building are shared with the non-streaming path
    // and the in-process server (issue #2173).
    let admission = super::chat_generation::ChatAdmission {
        live: live.clone(),
        budget_override,
        structured,
    };
    let generation = match super::chat_generation::prepare_chat_generation(
        &state,
        request,
        priority,
        admission,
        Some(prepared),
    )
    .await
    {
        Ok(generation) => generation,
        Err(err) => return err.into_response(),
    };
    let super::chat_generation::ChatGeneration {
        render_request,
        echo_scope,
        prepared,
        mut options,
        warmup_ctx,
        primed_open_thinking,
        primed_close_marker,
        echo_prefill,
    } = generation;
    options.diffusion.diffusing = request.params.diffusion.diffusing;
    // Retained for the post-completion warm-up (issue #1144). `warmup_enabled`
    // gates the per-token accumulation in the callback so a request that can
    // never warm up pays nothing for it.
    let warmup_enabled = warmup_ctx.is_some()
        && !crate::server::prompt_cache::boundary_snapshot_disabled()
        && !tool_calls::should_parse_tool_calls(request);

    // Extract usage settings for the streaming task.
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    // Logprobs configuration was attached by `prepare_chat_generation`.
    let top_k = request.top_logprobs.unwrap_or(0) as usize;
    let logprobs_enabled = request.logprobs == Some(true);

    let queue_reservation = match state.model_provider.reserve_single_stream_queue_slot() {
        Ok(reservation) => reservation,
        Err(err) => return generation_error_to_response(err).into_response(),
    };

    // b10621 `--skip-chat-parsing` forces a pure content parser, so tool calls
    // are NOT extracted (issue #1447). Gating here rather than at the emission
    // site turns off the accumulator, the end-of-stream parse, and the
    // `finish_reason` override together: leaving any of them on would report
    // the same call twice, once as the raw syntax in `delta.content` and once
    // as a tool-call delta.
    let parse_tools =
        !state.config.skip_chat_parsing && tool_calls::should_parse_tool_calls(request);
    // #2394: GLM-4.1V-Thinking's `<answer>` wrapper, matching the
    // non-streaming route.
    let answer_wrapper = tool_calls::answer_wrapper_enabled(&state.tokenizer);
    let tools_for_parser = if parse_tools {
        request.tools.clone()
    } else {
        None
    };
    let tool_choice = request.tool_choice.clone();
    // For the end-of-stream forced-tool-choice diagnostic (#1319).
    let forced_format = state.chat_template.forced_tool_call_format();

    // b10621 `reasoning_control` (#1444): arm realtime reasoning control for
    // this completion. The shared flag travels into the scheduler's thinking
    // tracker, and the registration makes the completion addressable by
    // `POST /v1/chat/completions/control` under its `chatcmpl-...` id for
    // exactly the lifetime of the generation task (the guard moves into the
    // blocking task below and drops when it exits, on every path).
    let control_force = (request.params.reasoning_control == Some(true))
        .then(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
    options.reasoning_control = control_force.clone();
    let control_registration =
        state
            .completion_controls
            .register(request_id.clone(), control_force, stream_owner.clone());

    // b10621 resumable stream (#1444): with `X-Conversation-Id` present,
    // create (or replace) the conversation's session and tee every SSE
    // payload into it. The session's cancellation token replaces the
    // per-connection one, so a client disconnect no longer aborts the
    // generation; `DELETE /v1/stream` and session replacement do.
    let session = match pending_stream {
        Some(pending) => match pending.begin_attempt() {
            Some(session) => Some(session),
            None => {
                return generation_error_to_response(anyhow::anyhow!(
                    "stream request was superseded or cancelled"
                ))
                .into_response();
            }
        },
        None => None,
    };

    // sse_channel also returns an SseKeepAlive that sends periodic
    // SSE comment events. This prevents proxy/client idle-timeout disconnects
    // during long prefill phases (32k+ token prompts) where no token event is
    // emitted until the first generated token arrives.
    let (events, stream, cancelled, keepalive) =
        sse_channel_resumable(100, state.config.sse_ping_interval, session);

    // Clone for the spawned task
    let request_id_clone = request_id.clone();
    let model_id_clone = model_id.clone();
    let finish_events = events.clone();
    let tokenizer = state.tokenizer.clone();

    // Clones for the post-completion warm-up (issue #1144), taken only when a
    // warm-up is actually possible so the ordinary streaming path allocates
    // nothing extra.
    let warmup_state = warmup_enabled.then(|| state.clone());
    // The warm-up renders the request as this turn rendered it, with any
    // re-injected reasoning (#2110), because that is what the next turn's own
    // fill reproduces (#2118).
    let warmup_request = warmup_enabled.then(|| render_request.as_ref().clone());
    // The streamed reply's reasoning is recorded for the next turn (#2110)
    // under the request's messages as the client sent them.
    let echo_record = echo_scope.map(|scope| (scope, request.messages.clone()));
    let echo_enabled = echo_record.is_some();

    // Spawn a blocking task to handle generation
    let admission =
        crate::server::model_provider::AdmissionWaiter::arm(&mut options, cancelled.clone());

    tokio::task::spawn_blocking(move || {
        // Keep the completion controllable for exactly the lifetime of this
        // task; the guard unregisters the id on drop, whatever exit path
        // the task takes (#1444).
        let _control_registration = control_registration;
        // Slot accounting (#1440): ties this request to a numbered slot for
        // GET /slots. Taken before `options` moves into the provider call.
        let slot = state.slots.begin(
            &prepared.prompt,
            super::slots::slot_params_json(&options, true),
            Some(options.max_tokens as i64),
        );
        // Send initial chunk with role
        let initial =
            ChatCompletionChunk::initial(request_id_clone.clone(), model_id_clone.clone());
        let _ = finish_events.json(&initial);

        // b10621 `echo` (#1470): a prefilled assistant message leads the
        // response when `echo` is set. Upstream reaches the same shape by not
        // priming its chat parser, so the first diff already carries the
        // continuation text; here it is one content delta ahead of the token
        // stream, which is byte-identical once the deltas are concatenated.
        if let Some(prefill) = echo_prefill.as_deref() {
            let chunk = ChatCompletionChunk::content_with_logprobs(
                request_id_clone.clone(),
                model_id_clone.clone(),
                prefill.to_string(),
                None,
            );
            let _ = finish_events.json(&chunk);
        }

        // Accumulate full output for tool call parsing at the end
        let token_events = finish_events.clone();
        let request_id_inner = request_id_clone.clone();
        let model_id_inner = model_id_clone.clone();

        // Single per-token lock (issue #633): the tool-call accumulator, the
        // stream filter, and the parallel logprob buffer live behind one Mutex
        // instead of three, so the hot callback locks once per token.
        //
        // Stream filter: strips model-specific structural tokens from content
        // deltas so clients never see <|channel>, <|tool_call>, <think>, etc.
        // Always on — even non-tool chat requests need to suppress thinking-
        // channel markers and stray turn tokens emitted by Gemma 4 and Qwen-
        // style reasoning models.
        //
        // When the generation prompt primed an open thinking marker — either
        // `<|channel>thought\n` (Gemma 4 enable_thinking=true) or `<think>\n`
        // (Qwen-style enable_thinking=true via OPEN_THINKING_SUFFIXES) — the
        // model's first emitted tokens are already reasoning content. Start
        // the filter in `Thinking` state so those tokens route to
        // `reasoning_content` until the model emits the matching close marker
        // (`<channel|>` or `</think>`); otherwise the scratchpad leaks to the
        // client when max_tokens is reached mid-reasoning.
        //
        // The logprob buffer holds one entry per `feed()` call. The stream
        // filter buffers incoming text fragments to handle delimiter matching at
        // token boundaries; when it later drains buffered bytes, the original
        // per-token `lp_data` is drained in lockstep with the filter's
        // `consumed_positions` output (drop `consumed - suppressed` emitted
        // entries; pop `suppressed` entries for placeholder chunks). This
        // preserves the upstream mlx-lm `replace(t, text="")` semantics so OpenAI
        // clients aligning by `choices[].logprobs.content` keep position info.
        // b10621 chat-parsing and reasoning-placement settings (issue #1447),
        // read once so both the per-token callback and the flush below see the
        // same values without reaching back into the shared state.
        let skip_chat_parsing = state.config.skip_chat_parsing;
        let reasoning_format = state.config.reasoning_format;
        let reasoning_alias_field = state.config.reasoning_alias_field;

        let think_controls = crate::server::qwen4_output_markers::stream_controls(
            crate::server::qwen4_output_markers::ThinkControls::for_state(&state).as_ref(),
            options.stop_sequences.as_deref(),
        );
        let cb_state = std::sync::Arc::new(std::sync::Mutex::new(StreamCallbackState {
            accumulated: String::new(),
            accumulated_controls: Vec::new(),
            think_controls,
            warmup_content: String::new(),
            echo_content: String::new(),
            echo_reasoning: String::new(),
            stream_filter: if primed_open_thinking {
                StreamFilter::new_primed_open_thinking()
            } else {
                StreamFilter::new()
            }
            .with_answer_wrapper(answer_wrapper)
            // #3959: a bare `<function=` block is a call when tools are parsed.
            .with_bare_function_calls(tools_for_parser.as_deref()),
            lp_buffer: std::collections::VecDeque::new(),
            thinking_echo: ThinkingDelimiterEcho::new(primed_close_marker.as_deref()),
            saw_content: false,
            saw_reasoning_content: false,
            tool_stream: tools_for_parser.as_deref().map(|tools| {
                super::tool_call_stream::ChatToolCallStream::new(
                    tools,
                    tool_choice
                        .as_ref()
                        .and_then(|choice| choice.specific_function()),
                    primed_open_thinking,
                )
            }),
        }));
        let cb_state_for_callback = cb_state.clone();

        let mut snapshot_mode = false;
        let mut previous_snapshot = None;
        let shape_snapshot = |raw: &str| {
            let combined;
            let raw = if let Some(prefill) = &echo_prefill {
                combined = format!("{prefill}{raw}");
                &combined
            } else {
                raw
            };
            if skip_chat_parsing {
                (
                    crate::server::ShapedResponse {
                        content: raw.to_owned(),
                        reasoning_content: None,
                    },
                    None,
                )
            } else if parse_tools {
                let (reply, parsed) = shape_tool_chat_reply(
                    raw,
                    tools_for_parser.as_deref(),
                    primed_open_thinking,
                    answer_wrapper,
                    reasoning_format,
                );
                (reply, Some(parsed))
            } else {
                (
                    shape_plain_chat_reply(
                        raw,
                        primed_open_thinking,
                        answer_wrapper,
                        reasoning_format,
                    ),
                    None,
                )
            }
        };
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
                cancelled.clone(),
                &live,
                |token, meta, lp_data| {
                    if meta.diffusion_snapshot {
                        let first = !snapshot_mode;
                        snapshot_mode = true;
                        if first && token.is_empty() {
                            return;
                        }
                        let (reply, _) = shape_snapshot(&token);
                        if previous_snapshot.as_ref() != Some(&reply) {
                            let mut chunk = ChatCompletionChunk::content_with_logprobs(
                                request_id_inner.clone(),
                                model_id_inner.clone(),
                                String::new(),
                                None,
                            );
                            set_snapshot_delta(&mut chunk, &reply, reasoning_alias_field);
                            let _ = token_events.json(&chunk);
                            previous_snapshot = Some(reply);
                        }
                        return;
                    }
                    // An empty piece with logprobs is a sampled token whose
                    // bytes do not complete a character yet (#3801): it still
                    // owns one `logprobs.content` entry, so it runs through the
                    // filter as an empty fragment. Without logprobs an empty
                    // piece carries nothing.
                    if token.is_empty() && !(logprobs_enabled && lp_data.is_some()) {
                        return;
                    }
                    slot.on_token(&token);
                    // Single lock per token (issue #633): accumulate raw text,
                    // push this token's lp_data, run the stream filter, and drain
                    // the lp buffer under one lock. `lp_data` is pushed before
                    // `feed()` because the filter may buffer the token internally
                    // until a partial-match ambiguity resolves; the original
                    // lp_data must stay available for placeholder chunks it later
                    // drains. The emitted chunks are collected and sent after the
                    // lock is released so the (uncontended) lock never spans a
                    // channel send.
                    let mut pending: Vec<ChatCompletionChunk> = Vec::new();
                    {
                        let Ok(mut cb) = cb_state_for_callback.lock() else {
                            return;
                        };
                        let cb = &mut *cb;

                        if parse_tools {
                            if let Some(range) = cb.think_controls.as_ref().and_then(|c| {
                                c.marker_range(&token, meta.token_id, cb.accumulated.len())
                            }) {
                                crate::server::qwen4_output_markers::append_structural_range(
                                    &mut cb.accumulated_controls,
                                    range,
                                );
                            }
                            cb.accumulated.push_str(&token);
                        }
                        if logprobs_enabled {
                            cb.lp_buffer.push_back(lp_data.clone());
                        }

                        // Split thinking scratchpad from user-facing content.
                        // Thinking goes out as `delta.reasoning_content`; regular
                        // text goes as `delta.content`.
                        //
                        // b10621 `--skip-chat-parsing` (issue #1447) turns every
                        // parser off, so the filter is bypassed and the token is
                        // emitted verbatim. Synthesizing the pass-through output
                        // rather than skipping the block keeps the logprob
                        // bookkeeping below on one code path: one position in,
                        // one position emitted, none suppressed.
                        let emit = if skip_chat_parsing {
                            FilterOutput {
                                content: Some(token.clone()),
                                reasoning: None,
                                suppressed_positions: 0,
                                consumed_positions: 1,
                                thinking_open: None,
                                thinking_close: None,
                                post_thinking_gap: None,
                            }
                        } else {
                            crate::server::qwen4_output_markers::feed_with_provenance(
                                cb.think_controls.as_ref(),
                                &mut cb.stream_filter,
                                &token,
                                meta.token_id,
                            )
                        };

                        // Drain the parallel lp_data buffer in lockstep with the
                        // filter's consumed_positions output, in token order:
                        // the emitted positions ride this fragment's visible
                        // chunk, the suppressed ones go out as placeholders.
                        let (mut emitted_lp, suppressed_lp) = if logprobs_enabled {
                            take_position_logprobs(&mut cb.lp_buffer, &emit)
                        } else {
                            (Vec::new(), Vec::new())
                        };

                        // Where the thoughts go is `--reasoning-format`'s
                        // decision: `deepseek` / `auto` route them to
                        // `delta.reasoning_content` only, `deepseek-legacy` to
                        // both, and `none` to `delta.content` only.
                        // #1470: under `none` / `deepseek-legacy` the thoughts
                        // reach `delta.content` WITH their literal delimiters
                        // and the gap after the close (#2394), so the
                        // concatenated stream equals the non-streaming
                        // `message.content` byte for byte. Resolved before the
                        // reasoning text is moved, because a close marker can
                        // arrive on a fragment that carries no reasoning.
                        let thoughts = if reasoning_format.keeps_thoughts_in_content() {
                            cb.thinking_echo.thoughts_in_content(&emit)
                        } else {
                            None
                        };
                        if let Some(reasoning_text) = emit.reasoning
                            && !reasoning_text.is_empty()
                            && reasoning_format.emits_reasoning_content()
                        {
                            if echo_enabled {
                                cb.echo_reasoning.push_str(&reasoning_text);
                            }
                            pending.push(ChatCompletionChunk::reasoning_content_with_alias_field(
                                request_id_inner.clone(),
                                model_id_inner.clone(),
                                reasoning_text,
                                reasoning_alias_field,
                            ));
                        }
                        if let Some(text) = thoughts {
                            pending.push(ChatCompletionChunk::content_with_logprobs(
                                request_id_inner.clone(),
                                model_id_inner.clone(),
                                text,
                                None,
                            ));
                        }

                        if let Some(text) = emit.content
                            && !text.is_empty()
                        {
                            if warmup_enabled {
                                cb.warmup_content.push_str(&text);
                            }
                            if echo_enabled {
                                cb.echo_content.push_str(&text);
                            }
                            // Every position this fragment emitted rides
                            // its text, which can be more than this token
                            // when the filter released held text (#3801).
                            let emitted = std::mem::take(&mut emitted_lp);
                            let logprobs = (!emitted.is_empty())
                                .then(|| build_chat_logprobs(&tokenizer, &emitted, top_k));
                            pending.push(ChatCompletionChunk::content_with_logprobs(
                                request_id_inner.clone(),
                                model_id_inner.clone(),
                                text,
                                logprobs,
                            ));
                        }

                        // Emitted positions that produced no visible content
                        // (a partial-UTF-8 token, reasoning text, a tool-call
                        // payload) still own their entries: one empty-content
                        // placeholder each, the shape the suppressed
                        // delimiters below use (#3801).
                        for lp in emitted_lp {
                            pending.push(ChatCompletionChunk::content_with_logprobs(
                                request_id_inner.clone(),
                                model_id_inner.clone(),
                                String::new(),
                                Some(build_single_token_chat_logprobs(&tokenizer, &lp, top_k)),
                            ));
                        }

                        // Preserve token-position alignment for parallel tool
                        // calls (upstream ml-explore/mlx-lm#1170, commit aa4f880). When
                        // the stream filter consumed a control-token delimiter
                        // (e.g. `<tool_call>`) it drained those bytes without
                        // producing output; with logprobs enabled, downstream
                        // consumers expect one event per token position, so emit
                        // an empty-content placeholder carrying the original
                        // per-token lp_data.
                        if logprobs_enabled && emit.suppressed_positions > 0 {
                            for slot_lp in suppressed_lp {
                                let logprobs = slot_lp.as_ref().map(|lp| {
                                    build_single_token_chat_logprobs(&tokenizer, lp, top_k)
                                });
                                pending.push(ChatCompletionChunk::content_with_logprobs(
                                    request_id_inner.clone(),
                                    model_id_inner.clone(),
                                    String::new(),
                                    logprobs,
                                ));
                            }
                        }

                        if let Some(tool_stream) = cb.tool_stream.as_mut() {
                            tool_stream.feed(
                                &token,
                                cb.think_controls.as_ref(),
                                meta.token_id,
                                &request_id_inner,
                                &model_id_inner,
                                &mut pending,
                            );
                        }

                        // Single check over the finalized batch rather than a
                        // flag set at each push site above: robust to any
                        // current or future branch that can push a
                        // content-carrying chunk (the placeholder push just
                        // above pushes an explicitly empty one, so it does not
                        // trip this). Read at finish time via
                        // `reasoning_display::is_reasoning_only`.
                        if !cb.saw_content && pending.iter().any(chunk_carries_content) {
                            cb.saw_content = true;
                        }
                        if !cb.saw_reasoning_content
                            && pending.iter().any(chunk_carries_reasoning_content)
                        {
                            cb.saw_reasoning_content = true;
                        }
                    }

                    for chunk in &pending {
                        let _ = token_events.json(chunk);
                    }
                },
                |stats| {
                    slot.on_prefill_progress(
                        stats.prompt_tokens,
                        stats.cached_tokens,
                        stats.processed,
                    );
                },
            );

        // Previews are revisions, not generated tokens. Only the committed
        // result participates in tool parsing, warm-up and reasoning records.
        let mut snapshot_calls = None;
        let final_snapshot = result.as_ref().ok().filter(|_| snapshot_mode).map(|r| {
            let (reply, parsed) = shape_snapshot(&r.text);
            snapshot_calls = parsed;
            if let Ok(mut cb) = cb_state.lock() {
                cb.saw_content = !reply.content.is_empty();
                cb.saw_reasoning_content = reply
                    .reasoning_content
                    .as_ref()
                    .is_some_and(|s| !s.is_empty());
                if echo_enabled {
                    cb.echo_content.clone_from(&reply.content);
                    cb.echo_reasoning = reply.reasoning_content.clone().unwrap_or_default();
                }
                if warmup_enabled {
                    cb.warmup_content.clone_from(&reply.content);
                }
            }
            reply
        });
        // Flush any remaining buffered content from the stream filter, and
        // resolve its thoughts-in-content form under `none` / `deepseek-legacy`
        // exactly as the per-token callback does.
        // The positions the filter still held leave with that tail, so the
        // streamed `logprobs.content` ends with one entry per token (#3801).
        let (remaining, remaining_thoughts, mut remaining_lp) = cb_state
            .lock()
            .ok()
            .map(|mut cb| {
                let remaining = cb.stream_filter.flush();
                let thoughts = if reasoning_format.keeps_thoughts_in_content() {
                    cb.thinking_echo.thoughts_in_content(&remaining)
                } else {
                    None
                };
                let held: Vec<TokenLogprobData> = cb.lp_buffer.drain(..).flatten().collect();
                (remaining, thoughts, held)
            })
            .unwrap_or_default();
        // Copies of the flushed tail for the reasoning re-echo record (#2110)
        // and the warm-up reply (#1144), taken before the chunks below move
        // the strings.
        let remaining_echo = if echo_enabled || warmup_enabled {
            (remaining.reasoning.clone(), remaining.content.clone())
        } else {
            (None, None)
        };
        // Tracks whether either branch below pushes real `delta.content`, so
        // `cb.saw_content` (read at finish time, see its doc comment) reflects
        // this end-of-stream flush too, not just the main per-token loop.
        let mut remaining_had_content = false;
        let mut remaining_had_reasoning = false;
        if let Some(text) = remaining.reasoning
            && !text.is_empty()
            && reasoning_format.emits_reasoning_content()
        {
            let chunk = ChatCompletionChunk::reasoning_content_with_alias_field(
                request_id_clone.clone(),
                model_id_clone.clone(),
                text,
                reasoning_alias_field,
            );
            let _ = finish_events.json(&chunk);
            remaining_had_reasoning = true;
        }
        if let Some(text) = remaining_thoughts {
            let chunk = ChatCompletionChunk::content_with_logprobs(
                request_id_clone.clone(),
                model_id_clone.clone(),
                text,
                None,
            );
            let _ = finish_events.json(&chunk);
            remaining_had_content = true;
        }
        if let Some(text) = remaining.content
            && !text.is_empty()
        {
            let held = std::mem::take(&mut remaining_lp);
            let logprobs =
                (!held.is_empty()).then(|| build_chat_logprobs(&tokenizer, &held, top_k));
            let chunk = ChatCompletionChunk::content_with_logprobs(
                request_id_clone.clone(),
                model_id_clone.clone(),
                text,
                logprobs,
            );
            let _ = finish_events.json(&chunk);
            remaining_had_content = true;
        }
        for lp in remaining_lp {
            let chunk = ChatCompletionChunk::content_with_logprobs(
                request_id_clone.clone(),
                model_id_clone.clone(),
                String::new(),
                Some(build_single_token_chat_logprobs(&tokenizer, &lp, top_k)),
            );
            let _ = finish_events.json(&chunk);
        }
        if (remaining_had_content || remaining_had_reasoning)
            && let Ok(mut cb) = cb_state.lock()
        {
            cb.saw_content |= remaining_had_content;
            cb.saw_reasoning_content |= remaining_had_reasoning;
            if echo_enabled {
                if remaining_had_reasoning && let Some(text) = remaining_echo.0.as_deref() {
                    cb.echo_reasoning.push_str(text);
                }
                if let Some(text) = remaining_echo.1.as_deref() {
                    cb.echo_content.push_str(text);
                }
            }
            // The flushed tail reached the client as content too, so the
            // warm-up's guess at the echoed reply must include it.
            if warmup_enabled && let Some(text) = remaining_echo.1.as_deref() {
                cb.warmup_content.push_str(text);
            }
        }

        if let Ok(r) = &result {
            slot.finish(
                r.prompt_tokens,
                r.cached_tokens,
                r.completion_tokens,
                &r.text,
            );
        }

        // Record the completion once (#1911), with the counts the usage chunk
        // below carries, whether or not `stream_options.include_usage` asked
        // for that chunk. A stream the client cancelled (a disconnect without
        // `X-Conversation-Id`, `DELETE /v1/stream`, or session replacement) is
        // not a completion. The worker still answers `Ok` with the partial
        // count after an abort, so the flag is what tells the two apart. A
        // resumable stream whose client only disconnected keeps generating,
        // leaves the flag clear and is counted.
        if let Ok(r) = &result
            && !cancelled.load(Ordering::Acquire)
        {
            state.metrics.record_request(
                r.prompt_tokens,
                r.completion_tokens,
                r.generation_time_ms,
            );
        }

        // Check for tool calls in accumulated output
        let mut finish_reason = match &result {
            Ok(r) => r.finish_reason.clone(),
            Err(_) => "error".to_string(),
        };

        let mut tool_call_turn = finish_reason == "tool_calls";
        if parse_tools
            && result.is_ok()
            && let Ok(cb) = cb_state.lock()
        {
            // Qwen4 (#3796): only control-produced thinking markers are
            // structural for the final parse, as for the streamed filter.
            let shaping = crate::server::qwen4_output_markers::ShapingText::from_control_ranges(
                cb.think_controls.as_ref(),
                &cb.accumulated,
                &cb.accumulated_controls,
            );
            let complete_prefix =
                tool_calls::inkling_output_at_limit(&shaping.text, &finish_reason);
            let tools_ref = tools_for_parser.as_deref();
            let (mut parsed, origins) = match snapshot_calls {
                Some(parsed) => (parsed, Vec::new()),
                None => {
                    let (mut parsed, origins) = {
                        let _scope = shaping.parse_scope();
                        tool_calls::parse_tool_calls_for_stream(
                            complete_prefix.unwrap_or(&shaping.text),
                            tools_ref,
                            primed_open_thinking,
                        )
                    };
                    shaping.unmask_parsed(&mut parsed);
                    let origins = origins
                        .into_iter()
                        .map(|origin| shaping.raw_offset(origin))
                        .collect();
                    (parsed, origins)
                }
            };
            if result.is_ok() && parsed.failed(&finish_reason) {
                let _ = finish_events.json(&tool_call_parse_error(&parsed.errors[0]));
                finish_events.done();
                return;
            }
            let specific_fn = tool_choice
                .as_ref()
                .and_then(|tc| tc.specific_function())
                .map(|s| s.to_string());
            // #1319: how many parsed calls reach the client as tool-call
            // deltas, through the same predicate the emission applies.
            let emitted =
                count_tool_calls_reaching_client(&parsed.tool_calls, specific_fn.as_deref());

            // Only validated calls can become actionable SSE deltas.
            let final_chunks = match cb.tool_stream.as_ref() {
                Some(tool_stream) => tool_stream.finish(
                    &mut parsed.tool_calls,
                    &origins,
                    &request_id_clone,
                    &model_id_clone,
                ),
                None => Vec::new(),
            };
            for chunk in &final_chunks {
                let _ = finish_events.json(chunk);
            }

            // Only calls that actually reached the client count: when the
            // named-function filter dropped every parsed call, the stream
            // carried no tool-call delta and must not claim `tool_calls`.
            // A failed generation stays `error` whatever its partial output
            // parsed as (#2877).
            if emitted > 0 && result.is_ok() {
                tool_call_turn = true;
                if finish_reason != "length" {
                    finish_reason = "tool_calls".to_string();
                }
            }
        }
        if !tool_call_turn {
            warn_unmet_tool_choice(tool_choice.as_ref(), forced_format, &finish_reason);
        }

        // Record the streamed reasoning for the next turn (issue #2110), from
        // exactly the deltas the client received. A tool-calling turn is
        // echoed back with its tool calls, which the store never fills.
        let mut stored_reasoning: Option<String> = None;
        if !tool_call_turn
            && result.is_ok()
            && let Some((scope, messages)) = &echo_record
            && let Ok(cb) = cb_state.lock()
            && state
                .reasoning_echo
                .record(scope, messages, &cb.echo_content, &cb.echo_reasoning)
        {
            stored_reasoning = Some(cb.echo_reasoning.clone());
        }

        // Warm the next turn's history prefix in the background (issue #1144).
        // Submitted after the stream's content is complete and before the
        // terminal chunks, on the generation thread that is about to go idle,
        // and after the record above so the reply renders with the reasoning
        // a content-only follow-up gets back from the store (#2118). Skipped
        // when the turn produced tool calls: that reply is echoed back as a
        // tool result, not as assistant content.
        if !tool_call_turn
            && let (Some(state), Some(request), Some(ctx)) =
                (&warmup_state, &warmup_request, &warmup_ctx)
        {
            let reply = cb_state
                .lock()
                .map(|cb| cb.warmup_content.clone())
                .unwrap_or_default();
            submit_next_turn_warmup(
                state,
                &live,
                request,
                ctx,
                &reply,
                stored_reasoning.as_deref(),
            );
        }

        // Whether the whole stream produced tokens but `delta.content` never
        // carried any of them, with the output having gone to
        // `delta.reasoning_content` instead (see `stream_reasoning_only`, and
        // `log_if_reasoning_only` for the non-streaming counterpart). An error
        // result generated no tokens to ask the question about.
        let reasoning_only = match &result {
            Ok(r) if !tool_call_turn => cb_state
                .lock()
                .map(|cb| {
                    stream_reasoning_only(
                        &r.text,
                        cb.saw_content,
                        cb.saw_reasoning_content,
                        &finish_reason,
                    )
                })
                .unwrap_or(false),
            _ => false,
        };

        // The stream is already open, so a failure travels as a frame, ahead
        // of the finish chunk so a client that stops reading at
        // `finish_reason` still receives it (#2877).
        if let Err(err) = &result {
            let _ = finish_events.json(&super::generation_error_response(err));
        }

        // Send finish chunk. It is the frame that carries this request's
        // speculative acceptance counters (#1314): the totals are final here,
        // and this is the chunk a client already reads for `finish_reason`.
        let mut finish = ChatCompletionChunk::finish(
            request_id_clone.clone(),
            model_id_clone.clone(),
            finish_reason,
        )
        .with_reasoning_only(reasoning_only)
        .with_timings(
            result
                .as_ref()
                .ok()
                .and_then(crate::server::types::native_completion::chat_timings),
        );
        if let Some(reply) = &final_snapshot {
            set_snapshot_delta(&mut finish, reply, reasoning_alias_field);
        }
        let _ = finish_events.json(&finish);

        // Send usage chunk if requested (stream_options.include_usage)
        if include_usage && let Ok(ref r) = result {
            let usage_chunk = ChatCompletionChunk::usage_with_cache(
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
        if let Some(pending) = pending_stream {
            pending.discard_attempt();
        }
        return generation_error_to_response(error).into_response();
    }

    if pending_stream.is_some_and(|pending| !pending.install()) {
        return generation_error_to_response(anyhow::anyhow!(
            "stream request was superseded or cancelled"
        ))
        .into_response();
    }

    sse_response(stream, keepalive)
}

/// Returns `true` when the request body carries at least one `video_url`
/// content part anywhere in `messages`. The check matches before the heavier
/// `extract_chat_video_paths` resolution step so non-video-capable models
/// can refuse the request without paying canonicalisation / disk-I/O cost.
/// Retained as the narrow `video_url`-only predicate the modality gate
/// subsumes; the shared `media_capability_rejection` covers image, audio and
/// video together (issue #1451), plus the video+audio combination for a
/// checkpoint that takes each alone but cannot merge both (issue #1349).
#[cfg_attr(not(test), allow(dead_code))]
fn request_has_video_blocks(request: &ChatCompletionRequest) -> bool {
    !request.video_urls().is_empty()
}

/// Validate the XTC (Exclude Top Choices) sampling parameter ranges.
///
/// `xtc_threshold` must be `0.0..=0.5` and `xtc_probability` must be
/// `0.0..=1.0` when set; an absent field (`None`) is always valid since the
/// server default then applies. Returns `Err` with a client-facing message
/// so the caller can surface a 400 `invalid_request_error` before any
/// generation work begins.
pub(crate) fn validate_xtc_params(
    xtc_threshold: Option<f32>,
    xtc_probability: Option<f32>,
) -> Result<(), &'static str> {
    if let Some(threshold) = xtc_threshold
        && !(0.0..=0.5).contains(&threshold)
    {
        return Err("xtc_threshold must be between 0.0 and 0.5");
    }
    if let Some(probability) = xtc_probability
        && !(0.0..=1.0).contains(&probability)
    {
        return Err("xtc_probability must be between 0.0 and 1.0");
    }
    Ok(())
}

/// Validate the top-n-sigma sampling parameter.
///
/// `top_n_sigma` must be finite and `>= 0.0` when set (`0.0` disables the
/// filter); an absent field (`None`) is always valid and resolves to the
/// disabled baseline. Returns `Err` with a client-facing message so the
/// caller can surface a 400 `invalid_request_error` before any generation
/// work begins.
pub(crate) fn validate_top_n_sigma(top_n_sigma: Option<f32>) -> Result<(), &'static str> {
    if let Some(value) = top_n_sigma
        && !(value.is_finite() && value >= 0.0)
    {
        return Err("top_n_sigma must be >= 0.0");
    }
    Ok(())
}

/// Validate the locally-typical-sampling parameter.
///
/// `typical_p` must be finite and in `(0.0, 1.0]` when set (`1.0` disables
/// the filter); an absent field (`None`) is always valid and lets the
/// server-wide `--typical` default apply. `0.0` is rejected rather than
/// treated as "keep one token": b10621's schema leaves the low end of the
/// range undeclared, and a zero cutoff would otherwise mask every token.
pub(crate) fn validate_typical_p(typical_p: Option<f32>) -> Result<(), &'static str> {
    if let Some(value) = typical_p
        && !(value.is_finite() && value > 0.0 && value <= 1.0)
    {
        return Err("typical_p must be in (0.0, 1.0]");
    }
    Ok(())
}

/// Maximum number of tools allowed in a single request.
pub(crate) const MAX_TOOLS: usize = 128;

/// Validate the chat tool fields shared by the single-node routes (chat
/// completions, Responses, Anthropic Messages) and the disaggregated router
/// front.
///
/// Every caller runs this before chat-template rendering so an invalid
/// `tool_choice` or oversized tool list cannot reach Jinja2. The `tool_choice`
/// rules live on [`ToolChoice::validate`] (#1319): unknown string modes,
/// `"required"` without tools, and a named function that is malformed or not
/// declared. A forced choice combined with a constraining `response_format`
/// is rejected here as well, since two grammars cannot be composed over one
/// generation. The unknown-mode string is byte-identical to the original
/// single-node guard.
pub(crate) fn validate_chat_tool_inputs(request: &ChatCompletionRequest) -> Result<(), String> {
    if let Some(choice) = &request.tool_choice {
        choice.validate(request.tools.as_deref())?;
        if choice.is_forced()
            && response_format_requests_constraint(request.response_format.as_ref())
        {
            return Err(
                "tool_choice 'required' or a named function cannot be combined with a \
                 response_format schema: the forced tool call and the response schema \
                 would each constrain the whole generation."
                    .to_string(),
            );
        }
    }

    if let Some(tools) = &request.tools
        && tools.len() > MAX_TOOLS
    {
        return Err(format!(
            "Too many tools: {}. Maximum allowed is {MAX_TOOLS}.",
            tools.len()
        ));
    }

    Ok(())
}

/// Whether `response_format` asks for constrained decoding. Absent and
/// `{"type": "text"}` both mean no. Every other shape counts as yes, including
/// an object with a missing or non-string `type`, which the structured-output
/// builder reads as text: such a value may be a schema request with a typo, so
/// callers fail closed on it. The disaggregated router front rejects every
/// value that counts, since its handoff cannot carry a constraint.
pub(crate) fn response_format_requests_constraint(
    response_format: Option<&serde_json::Value>,
) -> bool {
    response_format
        .is_some_and(|value| value.get("type").and_then(serde_json::Value::as_str) != Some("text"))
}

/// Whether the rendered chat prompt primed an open thinking block whose
/// close marker the model is expected to emit (`</think>` for Qwen-style,
/// `<channel|>` for Gemma 4). Callers use this to:
///
/// * initialize the streaming filter and non-streaming thinking stripper
///   so the first generated tokens surface as reasoning rather than
///   assistant content,
/// * choose `thinking_enter_block_on_start` for the scheduler's
///   `ThinkingState` so per-request `thinking_budget_tokens` counts every
///   emitted token from the start (otherwise the state would wait for an
///   opening token that never appears because the prompt already contains
///   it).
pub(crate) fn is_prompt_primed_open_thinking(
    markers: &crate::tokenizer::ThinkingMarkers,
    prompt: &str,
) -> bool {
    if markers.has_thinking() {
        return crate::reasoning_display::prompt_primed_open_thinking(markers, prompt);
    }
    legacy_primed_close_marker(prompt).is_some()
}

/// Suffix table this check used before it became marker-driven, kept as a
/// compatibility fallback for a tokenizer that declares no thinking markers.
///
/// The marker-driven path is strictly better when markers resolve, because it
/// reads the model's own spelling and tolerates the trailing whitespace a
/// template may strip. But it can only run when
/// [`MlxcelTokenizer::infer_thinking_markers`] finds its pair in the vocab, and
/// a model whose template primes `<think>` without declaring the token would
/// have gone from "primed" to "not primed" across this change. That is a
/// regression in the budget-accounting and unclosed-stripping paths even though
/// the reasoning filter itself is inert without markers, so the old behaviour is
/// preserved rather than assumed unreachable.
///
/// Every checkpoint on hand resolves markers (Gemma 4 through
/// `<|channel>` / `<channel|>`, Qwen and DeepSeek-V4 through
/// `<think>` / `</think>`), so this path is expected to be dead. It exists
/// because "expected to be dead" is not the same as "cannot be reached".
const LEGACY_OPEN_THINKING_SUFFIXES: &[(&str, &str)] = &[
    ("<|channel>thought\n", "<channel|>"),
    ("<think>\n", "</think>"),
];

fn legacy_primed_close_marker(prompt: &str) -> Option<&'static str> {
    LEGACY_OPEN_THINKING_SUFFIXES
        .iter()
        .find(|(suffix, _)| prompt.ends_with(*suffix))
        .map(|(_, close)| *close)
}

/// The close marker the model is expected to emit for the thinking block this
/// generation prompt primed, or `None` when it primed none.
///
/// Resolved from the tokenizer's own markers rather than a table of known
/// prompt suffixes (issue #1554). The table carried its trailing newline as a
/// literal, so a family whose template strips that newline (DeepSeek-V4 renders
/// a bare `<think>`) read as "not primed": the reasoning filter never entered
/// its thinking state, and the trace was dropped on a completed generation or
/// leaked into `content` when `max_tokens` cut it short. Deriving from markers
/// covers every family whose tokenizer declares them, and shares one
/// implementation with the CLI check that always did it this way.
///
/// Used by: server::chat_request (b10621 assistant prefill, #1470)
pub(crate) fn primed_open_thinking_close_marker(
    markers: &crate::tokenizer::ThinkingMarkers,
    prompt: &str,
) -> Option<String> {
    if markers.has_thinking() {
        return crate::reasoning_display::prompt_primed_open_close_marker(markers, prompt);
    }
    legacy_primed_close_marker(prompt).map(str::to_string)
}

/// Close markers for each supported open-thinking priming convention. Paired
/// by family with [`OPEN_THINKING_SUFFIXES`] — either one closes "a block
/// the prompt opened", so the post-processor treats the generation as
/// closed when any of them appears in the raw output.
const OPEN_THINKING_CLOSE_MARKERS: &[&str] = &[
    "<channel|>",
    "</think>",
    "<|close|>think<|sep|>",
    "</ifm|think>",
    "</ifm|think_fast>",
    "</ifm|think_faster>",
    "</think:opensource>",
];

/// Whether the prompt primed an open thinking block that the raw output never
/// closed.
///
/// True exactly when `primed` is set (the generation prompt ended with an open
/// thinking marker) and `raw_output` contains none of the close markers
/// (`<channel|>` for Gemma 4, `</think>` for Qwen-style). In that state the
/// whole generation is reasoning and the non-streaming `content` is emptied by
/// [`strip_unclosed_primed_thinking`], the only remaining caller.
///
/// This used to be the condition [`log_if_reasoning_only`] logged directly
/// (issue #467), scoped to prompts that primed an open thinking block. That
/// scope missed the far more common shape: a plain, unprimed request that
/// opens `<think>` on its own and exhausts `max_tokens` (or a reasoning
/// budget) before closing it, which empties `content` exactly the same way
/// with `primed` never true. [`log_if_reasoning_only`] now covers both by
/// checking the actually-shaped `content` instead of re-deriving emptiness
/// from `primed`, so this predicate's job is purely `content`-emptying.
fn primed_thinking_unclosed(raw_output: &str, primed: bool) -> bool {
    primed
        && !OPEN_THINKING_CLOSE_MARKERS
            .iter()
            .any(|m| raw_output.contains(m))
}

/// Whether this response's `content` came back empty despite real generation,
/// and log a diagnostic when so. `content` is the *already-shaped* text the
/// client is about to receive (post `shape_response`), not the raw model
/// output, so this correctly stays silent under `--reasoning-format none` /
/// `deepseek-legacy`, which deliberately keep the thinking block inside
/// `content` rather than emptying it.
///
/// Reuses [`crate::reasoning_display::is_reasoning_only`], the same predicate
/// the CLI's `generate` and `chat` REPL name this condition with (#1721), so
/// the two surfaces agree on what counts. `show_reasoning` is fixed to
/// `false`: unlike the CLI, the server never suppresses reasoning into a
/// hidden channel (`reasoning_content` is always additive alongside
/// `content`), so the check here fires whenever `content` is empty and
/// generation happened, regardless of priming — see
/// [`primed_thinking_unclosed`]'s doc comment for why that generalizes past
/// the narrower condition this used to log under issue #467.
///
/// Callers surface the resulting flag to the client via
/// `ChatCompletionResponse::with_reasoning_only` /
/// `ChatCompletionChunk::with_reasoning_only` instead of returning a silently
/// empty `content` with no signal that nothing else is coming.
pub(crate) fn log_if_reasoning_only(
    raw_generated_text: &str,
    content: &str,
    reasoning_content: Option<&str>,
    completion_tokens: usize,
    finish_reason: &str,
) -> bool {
    // `reasoning_content` gates the whole check, because the field asserts
    // where the output went, not merely that `content` came back empty.
    // `clean_structural_tokens` empties `content` for outputs that contain no
    // thinking block at all -- a Gemma 4 generation that is nothing but
    // `<turn|>` / `<channel|>` / `<|tool_call>` markers is reduced to "" with
    // `reasoning` left `None` -- and those must not claim the output stayed in
    // a reasoning channel that was never populated. Under every format that
    // does produce thoughts this stays true where it matters:
    // `deepseek` / `auto` put them in `reasoning_content`, and `none` /
    // `deepseek-legacy` keep them in `content`, which is then non-empty and
    // short-circuits below anyway. See `ReasoningFormat::emits_reasoning_content`.
    let reasoning_only = reasoning_content.is_some_and(|text| !text.trim().is_empty())
        && crate::reasoning_display::is_reasoning_only(
            raw_generated_text,
            !content.trim().is_empty(),
            false,
        );
    if reasoning_only {
        tracing::warn!(
            target: "mlxcel::thinking",
            completion_tokens = completion_tokens as u64,
            finish_reason = %finish_reason,
            "generation produced tokens but `content` is empty and all output \
             routed to `reasoning_content`; the decode may be truncated \
             (max_tokens or reasoning_budget exhausted before the model closed \
             its thinking block) or degenerate"
        );
    }
    reasoning_only
}

/// Whether a finished stream should carry `reasoning_only` on its terminal chunk.
///
/// Three conditions, all required:
///
/// - `finish_reason` is not `"tool_calls"`. A tool-calling turn legitimately
///   leaves `delta.content` empty for the whole stream: `FilterState::ToolCall`
///   suppresses the entire payload from the content channel, and it reaches the
///   client as `tool_calls` deltas instead. A model that answers with nothing
///   but a tool call -- the ordinary shape -- therefore ends with
///   `saw_content` false and a non-empty `result.text`, which
///   [`crate::reasoning_display::is_reasoning_only`] alone would report as
///   reasoning-only on every such request. The non-streaming path excludes its
///   tool-calls arm for the same reason; this keeps the two surfaces agreeing.
/// - The stream actually emitted reasoning. The field asserts the output stayed
///   in the reasoning channel, so a stream whose `content` emptied for some
///   other reason must not borrow that explanation. See
///   [`log_if_reasoning_only`], which gates on the shaped `reasoning_content`
///   for the same reason.
/// - [`crate::reasoning_display::is_reasoning_only`] agrees: tokens were
///   produced and none of them reached `delta.content`.
///
/// Used by: the streaming chat completion handler and the disaggregated
/// router's streaming chat reply (#2729), at finish time.
pub(crate) fn stream_reasoning_only(
    generated_text: &str,
    saw_content: bool,
    saw_reasoning_content: bool,
    finish_reason: &str,
) -> bool {
    finish_reason != "tool_calls"
        && saw_reasoning_content
        && crate::reasoning_display::is_reasoning_only(generated_text, saw_content, false)
}

/// Whether a streamed chunk carries non-empty `delta.reasoning_content`.
///
/// The `saw_reasoning_content` counterpart to [`chunk_carries_content`], read
/// from the same finalized `pending` batch so the two flags cannot disagree
/// about which chunks the client actually received.
fn chunk_carries_reasoning_content(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.first().is_some_and(|choice| {
        choice
            .delta
            .reasoning_content
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    })
}

/// Whether a streamed chunk carries non-empty `delta.content`.
///
/// Used to update [`StreamCallbackState::saw_content`] from the finalized
/// per-token `pending` batch: checking the built chunks rather than setting a
/// flag at each push site catches every current and future branch that can
/// put text in `delta.content` (the suppressed-logprob placeholder pushes an
/// explicitly empty string, so it correctly does not count).
fn chunk_carries_content(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.first().is_some_and(|choice| {
        choice
            .delta
            .content
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    })
}

/// Shape the displayed channels and extract calls from the same complete reply.
pub(crate) fn shape_tool_chat_reply(
    raw: &str,
    tools: Option<&[crate::server::types::request::Tool]>,
    primed: bool,
    answer_wrapper: bool,
    format: crate::server::ReasoningFormat,
) -> (
    crate::server::ShapedResponse,
    tool_calls::ToolCallParseResult,
) {
    let parsed = tool_calls::parse_tool_calls_with_context(raw, tools, primed);
    let answer = if answer_wrapper {
        tool_calls::strip_answer_wrapper(&parsed.content)
    } else {
        parsed.content.clone()
    };
    let answer = strip_unclosed_primed_thinking(answer, raw, primed);
    // Harmony's analysis channel is recognized by the tool parser.
    let reasoning = parsed
        .reasoning_content
        .clone()
        .or_else(|| extract_tool_reply_reasoning(raw, primed, tools));
    let shaped = crate::server::shape_response(
        format,
        answer.clone(),
        || tool_calls::content_with_thinking_block(raw, &answer, reasoning.as_deref()),
        reasoning.clone(),
    );
    (shaped, parsed)
}

/// Shape a completed generation into a chat reply when no tool-call parsing
/// applies: the single-node no-tools path and the disaggregated router's
/// non-stream chat reply both build `message.content` and
/// `message.reasoning_content` here, so the two cannot drift apart (#2715).
///
/// `raw` is the generated text exactly as detokenized. Structural markers and
/// thinking blocks are removed by [`tool_calls::clean_structural_tokens_with`]
/// (which also trims, so a SentencePiece leading space such as `" Café"`
/// becomes `"Café"`), the `<answer>` wrapper is stripped when
/// `answer_wrapper` is set (#2394), an unclosed primed thinking block empties
/// the answer, and `reasoning_format` places the thoughts (#1447).
pub(crate) fn shape_plain_chat_reply(
    raw: &str,
    primed_open_thinking: bool,
    answer_wrapper: bool,
    reasoning_format: crate::server::ReasoningFormat,
) -> crate::server::ShapedResponse {
    plain_chat_reply(raw, primed_open_thinking, answer_wrapper, reasoning_format).1
}

/// [`shape_plain_chat_reply`] plus the cleaned answer before
/// `--reasoning-format` placement, which the single-node route also feeds to
/// the next-turn prompt-cache warm-up.
fn plain_chat_reply(
    raw: &str,
    primed_open_thinking: bool,
    answer_wrapper: bool,
    reasoning_format: crate::server::ReasoningFormat,
) -> (String, crate::server::ShapedResponse) {
    // Surface the thinking scratchpad as `reasoning_content`, replayed through
    // the streaming `StreamFilter` so streaming and non-streaming responses
    // split reasoning from content identically. `None` for non-thinking models
    // leaves the field absent (Qwen `<think>`, Gemma 4 `<|channel>`).
    let reasoning = extract_reasoning_content(raw, primed_open_thinking);
    // Strip structural tokens so Gemma 4 (and similar) markers like
    // `<channel|>` / `<turn|>` never leak into plain chat responses. The
    // primed state decides where a lone close ends reasoning, as it does for
    // the stream filter (#4067).
    let cleaned = tool_calls::clean_structural_tokens_with(raw, primed_open_thinking);
    let cleaned = if answer_wrapper {
        tool_calls::strip_answer_wrapper(&cleaned)
    } else {
        cleaned
    };
    let answer = strip_unclosed_primed_thinking(cleaned, raw, primed_open_thinking);
    let shaped = crate::server::shape_response(
        reasoning_format,
        answer.clone(),
        || tool_calls::content_with_thinking_block(raw, &answer, reasoning.as_deref()),
        reasoning.clone(),
    );
    (answer, shaped)
}

/// A replacement frame always includes both channels, even when a revised
/// canvas has removed all previously displayed text from one of them.
fn set_snapshot_delta(
    chunk: &mut ChatCompletionChunk,
    reply: &crate::server::ShapedResponse,
    alias: crate::server::ReasoningAliasField,
) {
    let delta = &mut chunk.choices[0].delta;
    let reasoning = reply.reasoning_content.clone().unwrap_or_default();
    delta.content = Some(reply.content.clone());
    delta.reasoning = alias.emits_reasoning().then(|| reasoning.clone());
    delta.reasoning_content = Some(reasoning);
}

/// Strip reasoning content that would otherwise leak when the prompt primed
/// an open thinking block and the model never emitted its close marker.
///
/// * Returns `content` unchanged when the prompt did not prime open thinking.
/// * Returns `content` unchanged when `raw_output` contains any known close
///   marker (`<channel|>` for Gemma 4, `</think>` for Qwen-style) — the
///   regular parsers already handle that case.
/// * Returns an empty string when the whole generation was unclosed thinking
///   (see [`primed_thinking_unclosed`], the shared predicate the caller also
///   uses to emit the unclosed-thinking warning).
pub(crate) fn strip_unclosed_primed_thinking(
    content: String,
    raw_output: &str,
    primed: bool,
) -> String {
    if primed_thinking_unclosed(raw_output, primed) {
        String::new()
    } else {
        content
    }
}

/// Extract the reasoning / thinking scratchpad from a completed generation by
/// replaying the raw text through the same [`StreamFilter`] the streaming path
/// uses (`stream_chat_completion` builds the identical filter at the SSE
/// construction site). Reusing the filter is what guarantees streaming and
/// non-streaming surface the same `reasoning_content`: the filter's state
/// machine is deterministic over the concatenated input, so feeding the string
/// in fixed-size chunks (see [`collect_reasoning_chunked`]) accumulates the same
/// reasoning/content split as feeding it token-by-token (the parity is locked
/// by a unit test).
///
/// `primed_open_thinking` selects the filter's start state. A prompt that
/// primed an open thinking block (`<think>\n` for Qwen-style, or
/// `<|channel>thought\n` for Gemma 4 `enable_thinking=true`) starts the filter
/// inside `Thinking` so the leading generated tokens route to reasoning even
/// though the opening marker lives in the prompt, not the output. This mirrors
/// the non-streaming content path in [`strip_unclosed_primed_thinking`]: when
/// the whole window is unclosed thinking, all of it becomes `reasoning` and the
/// user-facing `content` is empty.
///
/// Returns `Some(reasoning)` when any reasoning text was captured, `None`
/// otherwise (so the response omits `reasoning_content` for non-thinking
/// models). Tool-call blocks are suppressed by the filter and never leak into
/// reasoning; they are materialized by the parser path instead.
pub(crate) fn extract_reasoning_content(
    raw_text: &str,
    primed_open_thinking: bool,
) -> Option<String> {
    extract_tool_reply_reasoning(raw_text, primed_open_thinking, None)
}

/// [`extract_reasoning_content`] for a request that parses tool calls with
/// `tools`: the replay filter treats bare `<function=` / `<invoke name=`
/// blocks as calls, as the streaming filter does
/// (`StreamFilter::with_bare_function_calls`), so a `<think>` block inside
/// one is call text on both paths, not reasoning (#4044).
///
/// This is the second replay of a tool-parsing reply: `parse_reply` already
/// replays it through an identically configured filter for the bare call
/// spans (`stream_filter::bare_call_spans`) when the reply has a bare opener
/// and a thinking marker. Both are linear, about 0.1 s per 500 KB together.
/// They stay separate because the spans are computed inside `tool_calls`,
/// below the routes that own the reasoning, and every route would have to
/// carry them across the parse to share one replay (#4067).
pub(crate) fn extract_tool_reply_reasoning(
    raw_text: &str,
    primed_open_thinking: bool,
    tools: Option<&[crate::server::types::request::Tool]>,
) -> Option<String> {
    let mut filter = if primed_open_thinking {
        StreamFilter::new_primed_open_thinking()
    } else {
        StreamFilter::new()
    }
    .with_bare_function_calls(tools);
    let reasoning = collect_reasoning_chunked(&mut filter, raw_text);
    if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    }
}

/// Chunk size for [`collect_reasoning_chunked`], in bytes.
const REASONING_REPLAY_CHUNK_BYTES: usize = 128;

/// Feed `text` through `filter` in roughly fixed-size chunks, then flush, and
/// return all reasoning the filter emitted.
///
/// Each `feed()` rescans its whole pending buffer once per delimiter hit, so a
/// single feed of untrusted model output packed with delimiters is quadratic
/// (tens of seconds for 32k repeated tool markers). Bounded chunks keep the
/// buffer small, matching the per-token feeding of the streaming path. Cuts are
/// moved forward to a UTF-8 char boundary so no multibyte char is split.
pub(crate) fn collect_reasoning_chunked(filter: &mut StreamFilter, text: &str) -> String {
    let mut reasoning = String::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + REASONING_REPLAY_CHUNK_BYTES).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        if let Some(r) = filter.feed(&text[start..end]).reasoning {
            reasoning.push_str(&r);
        }
        start = end;
    }
    if let Some(r) = filter.flush().reasoning {
        reasoning.push_str(&r);
    }
    reasoning
}

/// Build ServerGenerateOptions using request params with server config as defaults
///
/// The explicit per-request loop-detection override is read from `params` (the
/// vLLM `max_pattern_size` / `min_pattern_size` / `min_count` fields, issue
/// #432). The Gemma 4 family default-on is applied engine-side from the loaded
/// model type in
/// [`crate::server::request_options::build_server_generate_options`], but since
/// issue #967 it also requires the request to carry an amplifier. `params`
/// carries no tools and no `response_format`, so that signal cannot be derived
/// here and every caller must pass it explicitly as
/// `request_carries_loop_amplifier`. Chat-shaped callers compute it with
/// [`crate::server::request_options::chat_carries_loop_amplifier`]; raw-prompt
/// endpoints that accept neither tools nor a schema pass `false`.
#[allow(dead_code)]
pub(crate) fn build_generate_options(
    params: &SamplingParams,
    config: &ServerConfig,
    request_carries_loop_amplifier: bool,
) -> ServerGenerateOptions {
    build_generate_options_with_live(
        params,
        config,
        &config.live_settings(),
        request_carries_loop_amplifier,
    )
}

/// Build chat generation options from one captured settings snapshot.
pub(crate) fn build_generate_options_with_live(
    params: &SamplingParams,
    config: &ServerConfig,
    live: &LiveSettings,
    request_carries_loop_amplifier: bool,
) -> ServerGenerateOptions {
    // OpenAI `logit_bias` (#1485): keys are token ids as strings; a key
    // that is not an integer is tokenized at enqueue time and the bias
    // applies to every resulting token, the same string-key form b10621's
    // schema handler accepts. A present (even empty) map replaces the
    // server-wide `--logit-bias` set, as upstream's handler clears and
    // rebuilds the list.
    let (logit_bias, logit_bias_texts) = match &params.logit_bias {
        Some(map) => {
            let mut nums = Vec::new();
            let mut texts = Vec::new();
            for (key, &bias) in map {
                match key.parse::<i32>() {
                    Ok(id) => nums.push((id, bias)),
                    Err(_) => texts.push((key.clone(), bias)),
                }
            }
            // Deterministic application order across the HashMap.
            nums.sort_by_key(|&(id, _)| id);
            texts.sort_by(|a, b| a.0.cmp(&b.0));
            (Some(nums), texts)
        }
        None => (None, Vec::new()),
    };

    let mut options = build_server_generate_options_with_live(
        config,
        live,
        RequestOptionOverrides {
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_k: params.top_k.map(|k| k as i32),
            top_p: params.top_p,
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            seed: params.seed,
            frequency_penalty: params.frequency_penalty,
            presence_penalty: params.presence_penalty,
            dry_multiplier: params.dry_multiplier,
            dry_base: params.dry_base,
            dry_allowed_length: params.dry_allowed_length,
            dry_penalty_last_n: params.dry_penalty_last_n,
            dry_sequence_breakers: params.dry_sequence_breakers.clone(),
            xtc_probability: params.xtc_probability,
            xtc_threshold: params.xtc_threshold,
            top_n_sigma: params.top_n_sigma,
            typical_p: params.typical_p,
            p_less: params.p_less,
            // b10621 repeat_last_n / mlx-lm repetition_context_size: the
            // usize deserialization already rejects negatives (upstream's
            // schema floor is 0), so only the i32 clamp remains.
            penalty_last_n: params
                .repetition_context_size
                .map(|v| i32::try_from(v).unwrap_or(i32::MAX)),
            ignore_eos: params.ignore_eos,
            stop_sequences: params.stop.clone(),
            priority: RequestPriority::default(),
            // the caller (non_stream_chat_completion /
            // stream_chat_completion) sets `options.reasoning_budget`
            // explicitly after `build_generate_options` returns, so the
            // default here is just a placeholder.
            reasoning_budget: ReasoningBudgetOverride::default(),
            // Placeholder: the caller overrides this with
            // `is_prompt_primed_open_thinking(&state.thinking_markers, &prepared.prompt)` once the
            // chat template has rendered, so the value picked up by the
            // scheduler matches the actual prompt tail (Qwen `<think>\n`,
            // Gemma 4 `<|channel>thought\n`, or neither).
            thinking_enter_block_on_start: false,
            loop_detection_request: crate::server::request_options::loop_detection_from_request(
                params.max_pattern_size,
                params.min_pattern_size,
                params.min_count,
            ),
            request_carries_loop_amplifier,
            // #1485: the OpenAI-shaped surface exposes only logit_bias; the
            // mirostat / dynatemp / adaptive-p / min_keep / n_probs fields
            // are native-`/completion` schema, so the server-wide defaults
            // resolve for them.
            logit_bias,
            logit_bias_texts,
            dry_sequence_breaker_strings: None,
            mirostat: None,
            mirostat_tau: None,
            mirostat_eta: None,
            dynatemp_range: None,
            dynatemp_exponent: None,
            adaptive_target: None,
            adaptive_decay: None,
            adaptive_p_named: None,
            min_keep: None,
            n_probs: None,
            post_sampling_probs: None,
        },
    );
    // Only the OpenAI streaming routes consume replacement snapshots.
    options.diffusion = super::super::types::request::DiffusionRequestOptions {
        diffusing: false,
        ..params.diffusion
    };
    options
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::chat_request::request_has_effective_input;
    use crate::server::types::request::{FunctionDefinition, Tool};

    fn make_tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        }
    }

    #[test]
    fn max_tools_constant_is_128() {
        assert_eq!(MAX_TOOLS, 128);
    }

    /// A forced `tool_choice` whose tool schemas the grammar engine cannot
    /// express must not fail the request (#1319): the client asked for a tool
    /// call, not for a grammar, and the same request was served without any
    /// constraint before the choice was enforced. The compile failure degrades
    /// to the instruction-only path instead.
    /// Issue #3801: the streamed `logprobs.content` keeps one entry per token,
    /// in token order, across reasoning, held-back partial-UTF-8 tokens (empty
    /// fragments), text the filter holds while a delimiter may be starting, and
    /// tool-call delimiters and payload, once the end-of-stream tail drains
    /// what the filter still held.
    #[test]
    fn streamed_logprob_entries_cover_every_token_in_order() {
        let fragments = [
            "<think>",
            "plan",
            "</think>",
            "\n\n",
            "Hi ",
            "",
            "",
            "\u{1F600}",
            " <",
            "tool_call>",
            "{\"name\": \"f\", \"arguments\": {}}",
            "</tool_call>",
            " done <",
        ];
        let mut filter = StreamFilter::new();
        let mut buffer = std::collections::VecDeque::new();
        let mut seen = Vec::new();
        for (id, fragment) in fragments.iter().enumerate() {
            buffer.push_back(Some(TokenLogprobData {
                token_id: id as i32,
                logprob: -0.5,
                top_alternatives: Vec::new(),
            }));
            let emit = filter.feed(fragment);
            let (emitted, suppressed) = take_position_logprobs(&mut buffer, &emit);
            seen.extend(emitted.iter().map(|lp| lp.token_id));
            seen.extend(suppressed.iter().flatten().map(|lp| lp.token_id));
        }
        let _ = filter.flush();
        seen.extend(buffer.drain(..).flatten().map(|lp| lp.token_id));
        let expected: Vec<i32> = (0..fragments.len() as i32).collect();
        assert_eq!(seen, expected, "one entry per token, in token order");
    }

    /// Issue #3801: a token holding part of a character reports its own raw
    /// bytes, so the entries of a split character join back into it, while a
    /// whole-character token keeps the bytes of its text.
    #[test]
    fn logprob_bytes_are_the_token_raw_bytes_for_a_split_character() {
        let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
        let joined: Vec<u8> = [0xED, 0x95, 0x9C]
            .into_iter()
            .flat_map(|id| logprob_token_bytes(&tokenizer, id, &decode_token(&tokenizer, id)))
            .collect();
        assert_eq!(
            joined,
            "\u{D55C}".as_bytes(),
            "the split bytes rejoin into the character"
        );
        let lp = TokenLogprobData {
            token_id: 0xED,
            logprob: -0.25,
            top_alternatives: vec![(0xED, -0.25), (0x61, -2.0)],
        };
        let entry = token_lp_to_response(&tokenizer, &lp, 2);
        assert_eq!(entry.bytes, Some(vec![0xED]));
        assert_eq!(entry.top_logprobs[0].bytes, Some(vec![0xED]));
        assert_eq!(entry.top_logprobs[1].bytes, Some(b"a".to_vec()));
    }

    #[test]
    fn a_grammar_that_does_not_compile_degrades_to_instruction_only() {
        let tokenizer = MlxcelTokenizer::stub_all_byte_fallback();
        assert!(
            forced_constraint_or_instruction_only(&tokenizer, "start: %json").is_none(),
            "a grammar the engine rejects yields no constraint, not an error"
        );
        assert!(
            forced_constraint_or_instruction_only(
                &tokenizer,
                r#"start: "<tool_call>" %json {"type": "object"} "</tool_call>""#,
            )
            .is_some(),
            "a grammar that compiles still constrains the generation"
        );
    }

    /// The streaming finish path may only claim `finish_reason: "tool_calls"`
    /// when a tool-call delta actually reached the client (#1319). This is the
    /// pure gate behind that rule, extracted from
    /// [`stream_chat_completion`]'s `spawn_blocking` closure so it is testable
    /// on its own rather than only through a live SSE stream.
    #[test]
    fn count_tool_calls_reaching_client_counts_every_call_when_choice_is_required() {
        let calls = [
            tool_calls::ParsedToolCall {
                name: "get_time".to_string(),
                arguments: "{}".to_string(),
                ..Default::default()
            },
            tool_calls::ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: "{}".to_string(),
                ..Default::default()
            },
        ];
        assert_eq!(count_tool_calls_reaching_client(&calls, None), 2);
    }

    /// A named `tool_choice` filter must count only the matching call, and the
    /// streaming loop's per-call predicate must agree with that count so the
    /// two can never disagree about what reached the client.
    #[test]
    fn count_tool_calls_reaching_client_counts_only_the_named_function() {
        let calls = [
            tool_calls::ParsedToolCall {
                name: "get_time".to_string(),
                arguments: "{}".to_string(),
                ..Default::default()
            },
            tool_calls::ParsedToolCall {
                name: "get_weather".to_string(),
                arguments: "{}".to_string(),
                ..Default::default()
            },
        ];
        assert_eq!(
            count_tool_calls_reaching_client(&calls, Some("get_weather")),
            1
        );
        assert!(tool_call_matches_choice("get_weather", Some("get_weather")));
        assert!(!tool_call_matches_choice("get_time", Some("get_weather")));
    }

    /// When the named-function filter matches none of the parsed calls, the
    /// count is zero: this is the exact condition that must keep
    /// `finish_reason` from claiming `"tool_calls"` in the streaming path,
    /// since no tool-call delta was sent to the client (#1319).
    #[test]
    fn count_tool_calls_reaching_client_is_zero_when_the_named_filter_matches_nothing() {
        let calls = [tool_calls::ParsedToolCall {
            name: "get_time".to_string(),
            arguments: "{}".to_string(),
            ..Default::default()
        }];
        assert_eq!(
            count_tool_calls_reaching_client(&calls, Some("get_weather")),
            0
        );
    }

    // -- XTC (Exclude Top Choices) request validation --

    #[test]
    fn validate_xtc_params_accepts_unset_fields() {
        assert!(validate_xtc_params(None, None).is_ok());
    }

    #[test]
    fn validate_xtc_params_accepts_in_range_boundaries() {
        assert!(validate_xtc_params(Some(0.0), Some(0.0)).is_ok());
        assert!(validate_xtc_params(Some(0.5), Some(1.0)).is_ok());
        assert!(validate_xtc_params(Some(0.1), Some(0.4)).is_ok());
    }

    #[test]
    fn validate_xtc_params_rejects_out_of_range_threshold() {
        // Above the 0.5 upper bound.
        assert_eq!(
            validate_xtc_params(Some(0.6), None),
            Err("xtc_threshold must be between 0.0 and 0.5")
        );
        // Below the 0.0 lower bound.
        assert_eq!(
            validate_xtc_params(Some(-0.1), None),
            Err("xtc_threshold must be between 0.0 and 0.5")
        );
    }

    #[test]
    fn validate_xtc_params_rejects_out_of_range_probability() {
        // Above the 1.0 upper bound.
        assert_eq!(
            validate_xtc_params(None, Some(1.1)),
            Err("xtc_probability must be between 0.0 and 1.0")
        );
        // Below the 0.0 lower bound.
        assert_eq!(
            validate_xtc_params(None, Some(-0.5)),
            Err("xtc_probability must be between 0.0 and 1.0")
        );
    }

    #[test]
    fn validate_top_n_sigma_accepts_unset_zero_and_positive() {
        assert!(validate_top_n_sigma(None).is_ok());
        assert!(validate_top_n_sigma(Some(0.0)).is_ok());
        assert!(validate_top_n_sigma(Some(1.0)).is_ok());
        assert!(validate_top_n_sigma(Some(100.0)).is_ok());
    }

    #[test]
    fn chat_accepts_p_less_bool() {
        let request: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"p_less":true}"#,
        )
        .unwrap();
        assert_eq!(request.params.p_less, Some(true));
    }

    #[test]
    fn chat_rejects_negative_top_n_sigma() {
        assert_eq!(
            validate_top_n_sigma(Some(-1.0)),
            Err("top_n_sigma must be >= 0.0")
        );
        assert_eq!(
            validate_top_n_sigma(Some(-0.001)),
            Err("top_n_sigma must be >= 0.0")
        );
    }

    #[test]
    fn validate_top_n_sigma_rejects_non_finite() {
        assert_eq!(
            validate_top_n_sigma(Some(f32::NAN)),
            Err("top_n_sigma must be >= 0.0")
        );
        assert_eq!(
            validate_top_n_sigma(Some(f32::INFINITY)),
            Err("top_n_sigma must be >= 0.0")
        );
    }

    #[test]
    fn validate_typical_p_accepts_unset_disabled_and_in_range() {
        assert!(validate_typical_p(None).is_ok());
        assert!(validate_typical_p(Some(1.0)).is_ok());
        assert!(validate_typical_p(Some(0.5)).is_ok());
        assert!(validate_typical_p(Some(0.001)).is_ok());
    }

    #[test]
    fn chat_rejects_out_of_domain_typical_p() {
        for bad in [0.0f32, -0.5, 1.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                validate_typical_p(Some(bad)),
                Err("typical_p must be in (0.0, 1.0]"),
                "typical_p={bad} must be rejected"
            );
        }
    }

    #[test]
    fn validate_xtc_params_checks_threshold_before_probability() {
        // Both fields invalid: the threshold check runs first.
        assert_eq!(
            validate_xtc_params(Some(0.9), Some(2.0)),
            Err("xtc_threshold must be between 0.0 and 0.5")
        );
    }

    #[test]
    fn tools_below_limit_accepted() {
        // Build a vec of exactly MAX_TOOLS tools — should not exceed the limit
        let tools: Vec<Tool> = (0..MAX_TOOLS)
            .map(|i| make_tool(&format!("fn_{i}")))
            .collect();
        assert!(tools.len() <= MAX_TOOLS);
    }

    #[test]
    fn tools_above_limit_detected() {
        // Build a vec of MAX_TOOLS + 1 tools — must exceed the limit
        let tools: Vec<Tool> = (0..=MAX_TOOLS)
            .map(|i| make_tool(&format!("fn_{i}")))
            .collect();
        assert!(tools.len() > MAX_TOOLS);
    }

    // -- prompt-primed open-thinking detection (marker-driven, issue #1554) --

    fn markers_for(open: &str, close: &str) -> crate::tokenizer::ThinkingMarkers {
        crate::tokenizer::ThinkingMarkers {
            think_start: Some(open.to_string()),
            think_end: Some(close.to_string()),
            think_start_tokens: Some(vec![1]),
            think_end_tokens: Some(vec![2]),
            ..Default::default()
        }
    }

    #[test]
    fn prompt_primed_detection_matches_exact_suffix() {
        let m = markers_for("<|channel>thought", "<channel|>");
        assert!(is_prompt_primed_open_thinking(
            &m,
            "<|turn>model\n<|channel>thought\n"
        ));
    }

    #[test]
    fn prompt_primed_detection_rejects_closed_priming() {
        // `enable_thinking=false` templates end with the CLOSED priming.
        let m = markers_for("<|channel>thought", "<channel|>");
        assert!(!is_prompt_primed_open_thinking(
            &m,
            "<|turn>model\n<|channel>thought\n<channel|>\n"
        ));
    }

    #[test]
    fn prompt_primed_detection_rejects_unrelated_endings() {
        let m = markers_for("<|channel>thought", "<channel|>");
        assert!(!is_prompt_primed_open_thinking(&m, "<|turn>model\n"));
        assert!(!is_prompt_primed_open_thinking(&m, ""));
        assert!(!is_prompt_primed_open_thinking(&m, "some content"));
    }

    /// Issue #1554: DeepSeek-V4's template strips the newline after its open
    /// marker, so the prompt ends with a bare `<think>`. The previous
    /// implementation matched a table of literal suffixes that each carried a
    /// trailing `\n`, so this read as "not primed": the reasoning filter never
    /// entered its thinking state, and the trace was dropped on a completed
    /// generation or leaked into `content` when `max_tokens` cut it short.
    #[test]
    fn prompt_primed_detection_accepts_a_newline_free_open_marker() {
        let m = markers_for("<think>", "</think>");
        // The real DeepSeek-V4 render, tail-exact.
        assert!(is_prompt_primed_open_thinking(
            &m,
            "<\u{ff5c}User\u{ff5c}>hi<\u{ff5c}Assistant\u{ff5c}><think>"
        ));
        assert_eq!(
            primed_open_thinking_close_marker(
                &m,
                "<\u{ff5c}User\u{ff5c}>hi<\u{ff5c}Assistant\u{ff5c}><think>"
            )
            .as_deref(),
            Some("</think>")
        );
        // The Qwen-style newline form still works: whitespace is trimmed, not
        // required.
        assert!(is_prompt_primed_open_thinking(&m, "<think>\n"));
        // A closed block is not primed.
        assert!(!is_prompt_primed_open_thinking(&m, "<think>\n</think>"));
    }

    /// Without markers the check falls back to the pre-#1554 suffix table, so
    /// no prompt shape that was primed before this change stops being primed.
    /// The marker-driven path can only run when the tokenizer declares its
    /// pair, and a model that primes `<think>` without declaring the token
    /// would otherwise have silently lost its budget accounting and unclosed
    /// stripping.
    #[test]
    fn prompt_primed_detection_falls_back_to_the_legacy_table_without_markers() {
        let none = crate::tokenizer::ThinkingMarkers::default();

        // Both shapes the old table covered still read as primed.
        assert!(is_prompt_primed_open_thinking(&none, "<think>\n"));
        assert_eq!(
            primed_open_thinking_close_marker(&none, "<think>\n").as_deref(),
            Some("</think>")
        );
        assert!(is_prompt_primed_open_thinking(
            &none,
            "<|turn>model\n<|channel>thought\n"
        ));
        assert_eq!(
            primed_open_thinking_close_marker(&none, "<|turn>model\n<|channel>thought\n")
                .as_deref(),
            Some("<channel|>")
        );

        // And what the old table rejected is still rejected: the fallback is
        // the old behaviour exactly, not a looser version of it.
        assert!(!is_prompt_primed_open_thinking(&none, "<think>"));
        assert!(!is_prompt_primed_open_thinking(&none, ""));
        assert!(!is_prompt_primed_open_thinking(&none, "some content"));
        assert!(!is_prompt_primed_open_thinking(
            &none,
            "<|turn>model\n<|channel>thought\n<channel|>\n"
        ));
    }

    // -- strip_unclosed_primed_thinking --

    #[test]
    fn strip_unclosed_primed_thinking_empties_when_primed_and_no_close() {
        // Classic failure mode: model hit max_tokens inside the primed
        // channel, raw output contains no `<channel|>`. Return empty content.
        let content = "reasoning overflow".to_string();
        let raw = "reasoning overflow";
        assert_eq!(
            strip_unclosed_primed_thinking(content, raw, true),
            String::new()
        );
    }

    #[test]
    fn strip_unclosed_primed_thinking_preserves_when_close_present() {
        // Primed but model DID close the channel. The parser already
        // stripped the thinking block; whatever remains in `content` is
        // real user-visible text and must pass through.
        let content = "the answer".to_string();
        let raw = "thinking<channel|>the answer";
        assert_eq!(
            strip_unclosed_primed_thinking(content.clone(), raw, true),
            content
        );
    }

    #[test]
    fn strip_unclosed_primed_thinking_noop_when_not_primed() {
        // Non-primed requests (enable_thinking=false, or non-Gemma model)
        // must never be touched by this helper — preserves backward compat
        // for every other template.
        let content = "whatever the parser returned".to_string();
        let raw = "whatever the parser returned";
        assert_eq!(
            strip_unclosed_primed_thinking(content.clone(), raw, false),
            content
        );
    }

    // -- primed_thinking_unclosed (issue #467 unclosed-thinking surface) --

    #[test]
    fn primed_thinking_unclosed_true_when_primed_and_no_close_marker() {
        // The reported failure shape: primed Gemma 4 channel, degenerate output
        // with no `<channel|>` close marker anywhere. This is the condition the
        // non-streaming path warns on instead of silently emptying content.
        assert!(primed_thinking_unclosed(
            "1\n//\n same////\n1 uma\n//\n//",
            true
        ));
    }

    #[test]
    fn primed_thinking_unclosed_false_when_close_marker_present() {
        // A real close marker (either family) means the block closed normally.
        assert!(!primed_thinking_unclosed(
            "thinking<channel|>the answer",
            true
        ));
        assert!(!primed_thinking_unclosed("reasoning</think>done", true));
    }

    #[test]
    fn primed_thinking_unclosed_false_when_not_primed() {
        // Non-primed requests are never flagged, even without a close marker.
        assert!(!primed_thinking_unclosed(
            "plain answer with no markers",
            false
        ));
    }

    #[test]
    fn primed_thinking_unclosed_is_the_content_emptying_predicate() {
        // The predicate is the single source of truth: it is true exactly when
        // strip_unclosed_primed_thinking empties content, so the two can never
        // disagree about what content ends up empty.
        let unclosed = "all reasoning, never closed";
        assert!(primed_thinking_unclosed(unclosed, true));
        assert_eq!(
            strip_unclosed_primed_thinking("x".to_string(), unclosed, true),
            String::new()
        );

        let closed = "reasoning<channel|>answer";
        assert!(!primed_thinking_unclosed(closed, true));
        assert_eq!(
            strip_unclosed_primed_thinking("answer".to_string(), closed, true),
            "answer"
        );
    }

    // -- log_if_reasoning_only --

    #[test]
    fn log_if_reasoning_only_true_when_content_empty_and_generation_happened() {
        assert!(log_if_reasoning_only(
            "<think>reasoning that never closes",
            "",
            Some("reasoning that never closes"),
            128,
            "length",
        ));
    }

    #[test]
    fn log_if_reasoning_only_false_when_content_present() {
        assert!(!log_if_reasoning_only(
            "<think>reasoning</think>the answer",
            "the answer",
            Some("reasoning"),
            64,
            "stop",
        ));
    }

    #[test]
    fn log_if_reasoning_only_false_when_nothing_was_generated() {
        // Zero completion tokens is a different fact from a suppressed
        // channel, and must not borrow this explanation (mirrors
        // `reasoning_display::is_reasoning_only`'s own `reasoning_only_is_false_
        // when_nothing_was_generated` case).
        assert!(!log_if_reasoning_only("", "", None, 0, "stop"));
    }

    #[test]
    fn log_if_reasoning_only_generalizes_primed_thinking_unclosed() {
        // Whenever the narrower primed-only condition fires, the general
        // content-emptying check must also fire: `primed_thinking_unclosed`
        // driving `strip_unclosed_primed_thinking` to empty `content` is
        // exactly the situation this function names from the shaped result.
        let raw = "all reasoning, never closed";
        assert!(primed_thinking_unclosed(raw, true));
        assert!(log_if_reasoning_only(raw, "", Some(raw), 32, "length"));
    }

    #[test]
    fn log_if_reasoning_only_covers_the_unprimed_case_primed_thinking_unclosed_misses() {
        // The common real-world shape this generalizes to (issue #467 only
        // covered the primed case): a plain, unprimed request opens its own
        // `<think>` block and exhausts its token budget before closing it.
        // `primed` is false here, so `primed_thinking_unclosed` never fires,
        // but `content` still ends up empty and generation still happened.
        let raw = "<think>still reasoning when the budget ran out";
        assert!(!primed_thinking_unclosed(raw, false));
        assert!(log_if_reasoning_only(raw, "", Some(raw), 512, "length"));
    }

    #[test]
    fn log_if_reasoning_only_false_without_reasoning_content() {
        // `reasoning_only` asserts the output stayed in the reasoning channel.
        // A generation that emptied `content` with nothing in
        // `reasoning_content` must not claim it: there was no reasoning.
        assert!(!log_if_reasoning_only("<turn|>", "", None, 8, "length"));
        // An empty-but-present reasoning string is the same non-fact.
        assert!(!log_if_reasoning_only(
            "<turn|>",
            "",
            Some("   "),
            8,
            "length"
        ));
    }

    #[test]
    fn log_if_reasoning_only_false_for_structural_marker_only_output() {
        // The concrete reachable shape, driven through the real shaping helper
        // rather than a hand-written pair: Gemma 4 emits nothing but structural
        // markers when no tools are present in the request (see
        // `clean_structural_tokens`'s doc comment). `content` is emptied, no
        // thinking block exists, so `reasoning` is `None` -- and the response
        // must not be reported as reasoning-only.
        let raw = "<|turn><channel|><|tool_call>";
        let cleaned = crate::server::tool_calls::clean_structural_tokens(raw);
        assert_eq!(
            cleaned, "",
            "precondition: structural markers reduce to empty content"
        );

        let shaped = crate::server::shape_response(
            crate::server::ReasoningFormat::Auto,
            cleaned,
            || raw.to_string(),
            None,
        );
        assert_eq!(
            shaped.reasoning_content, None,
            "precondition: no thoughts extracted"
        );

        assert!(!log_if_reasoning_only(
            raw,
            &shaped.content,
            shaped.reasoning_content.as_deref(),
            12,
            "length",
        ));
    }

    // -- stream_reasoning_only --

    #[test]
    fn stream_reasoning_only_true_for_a_stream_truncated_mid_thought() {
        // The target case: tokens were produced, they all went to
        // `delta.reasoning_content`, and the budget ran out before the model
        // closed its thinking block.
        assert!(stream_reasoning_only(
            "<think>still reasoning when the budget ran out",
            false,
            true,
            "length",
        ));
    }

    #[test]
    fn stream_reasoning_only_false_for_a_tool_calling_stream() {
        // `FilterState::ToolCall` suppresses the whole tool-call payload from
        // `delta.content`, so a model that answers with nothing but a tool call
        // ends the stream with `saw_content` false and a non-empty
        // `result.text` -- exactly the shape `is_reasoning_only` alone reports
        // as true. Empty content is normal here and reaches the client as
        // tool-call deltas, so the terminal chunk must not claim reasoning.
        // The non-streaming path excludes its tool-calls arm for the same
        // reason; without this gate the two surfaces disagree.
        assert!(!stream_reasoning_only(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>",
            false,
            false,
            "tool_calls",
        ));
        // Still excluded even if the turn also emitted thoughts before the call.
        assert!(!stream_reasoning_only(
            "<think>which tool?</think><tool_call>{}</tool_call>",
            false,
            true,
            "tool_calls",
        ));
    }

    #[test]
    fn stream_reasoning_only_false_when_the_stream_emitted_no_reasoning() {
        // Content emptied for some reason other than reasoning: nothing routed
        // to `delta.reasoning_content`, so the claim would be false.
        assert!(!stream_reasoning_only(
            "<|turn><channel|>",
            false,
            false,
            "length"
        ));
    }

    #[test]
    fn stream_reasoning_only_false_when_content_reached_the_client() {
        assert!(!stream_reasoning_only(
            "<think>thought</think>the answer",
            true,
            true,
            "stop",
        ));
    }

    #[test]
    fn stream_reasoning_only_false_when_nothing_was_generated() {
        assert!(!stream_reasoning_only("", false, false, "stop"));
    }

    // -- chunk_carries_reasoning_content --

    #[test]
    fn chunk_carries_reasoning_content_true_for_reasoning_chunk() {
        let chunk = ChatCompletionChunk::reasoning_content(
            "id".to_string(),
            "model".to_string(),
            "still thinking".to_string(),
        );
        assert!(chunk_carries_reasoning_content(&chunk));
        // The two helpers must classify the same chunk into different channels.
        assert!(!chunk_carries_content(&chunk));
    }

    #[test]
    fn chunk_carries_reasoning_content_false_for_content_chunk() {
        let chunk =
            ChatCompletionChunk::content("id".to_string(), "model".to_string(), "hi".to_string());
        assert!(!chunk_carries_reasoning_content(&chunk));
    }

    // -- chunk_carries_content --

    #[test]
    fn chunk_carries_content_true_for_non_empty_delta_content() {
        let chunk =
            ChatCompletionChunk::content("id".to_string(), "model".to_string(), "hi".to_string());
        assert!(chunk_carries_content(&chunk));
    }

    #[test]
    fn chunk_carries_content_false_for_empty_placeholder() {
        // The suppressed-logprob placeholder pushes `Some("")`, not `None`;
        // must not count as content.
        let chunk = ChatCompletionChunk::content_with_logprobs(
            "id".to_string(),
            "model".to_string(),
            String::new(),
            None,
        );
        assert!(!chunk_carries_content(&chunk));
    }

    #[test]
    fn chunk_carries_content_false_for_reasoning_only_chunk() {
        let chunk = ChatCompletionChunk::reasoning_content(
            "id".to_string(),
            "model".to_string(),
            "still thinking".to_string(),
        );
        assert!(!chunk_carries_content(&chunk));
    }

    // -- extract_reasoning_content (non-streaming reasoning surface) --

    #[test]
    fn extract_reasoning_qwen_think_block() {
        // Qwen-style: a closed <think>…</think> block before the answer. The
        // reasoning is captured; the answer stays out of reasoning.
        let raw = "<think>reasoning</think>the answer";
        assert_eq!(
            extract_reasoning_content(raw, false),
            Some("reasoning".to_string())
        );
    }

    #[test]
    fn extract_reasoning_qwen_primed_open() {
        // enable_thinking=true primes `<think>\n` in the prompt, so the raw
        // output starts mid-think with no opening marker. The filter must
        // start in Thinking and route the leading tokens to reasoning until
        // the close marker.
        let raw = "reasoning</think>the answer";
        assert_eq!(
            extract_reasoning_content(raw, true),
            Some("reasoning".to_string())
        );
    }

    #[test]
    fn extract_reasoning_gemma4_channel_block() {
        // Gemma 4: a full <|channel>…<channel|> block before the answer.
        let raw = "<|channel>thought\ndeliberating<channel|>the answer";
        assert_eq!(
            extract_reasoning_content(raw, false),
            Some("\ndeliberating".to_string())
        );
    }

    #[test]
    fn extract_reasoning_gemma4_primed_all_thinking() {
        // Gemma 4 enable_thinking=true primes `<|channel>thought\n`; if the
        // model fills the whole window without ever emitting `<channel|>`, the
        // entire generation is reasoning and the user-facing content is empty.
        // Mirrors the content side (strip_unclosed_primed_thinking ->
        // String::new()) and the parser's all-thinking branch.
        let raw = "still deliberating about hash tables with no close marker";
        assert_eq!(
            extract_reasoning_content(raw, true),
            Some("still deliberating about hash tables with no close marker".to_string())
        );
    }

    #[test]
    fn extract_reasoning_none_for_plain_content() {
        // A non-thinking model (no markers, not primed) yields no reasoning,
        // so the response omits `reasoning_content`.
        assert_eq!(
            extract_reasoning_content("just a normal answer", false),
            None
        );
    }

    // -- streaming / non-streaming parity ---------------------------
    //
    // The non-streaming extractor feeds the whole generated string through the
    // same StreamFilter the streaming path feeds token-by-token. This locks
    // the equivalence: the accumulated (content, reasoning) split must be
    // identical regardless of how the input is fragmented.

    fn absorb(
        out: crate::server::tool_calls::stream_filter::FilterOutput,
        content: &mut String,
        reasoning: &mut String,
    ) {
        if let Some(c) = out.content {
            content.push_str(&c);
        }
        if let Some(r) = out.reasoning {
            reasoning.push_str(&r);
        }
    }

    fn split_whole(text: &str, primed: bool) -> (String, String) {
        let mut f = if primed {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        };
        let (mut content, mut reasoning) = (String::new(), String::new());
        absorb(f.feed(text), &mut content, &mut reasoning);
        absorb(f.flush(), &mut content, &mut reasoning);
        (content, reasoning)
    }

    fn split_chunked(text: &str, primed: bool) -> (String, String) {
        let mut f = if primed {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        };
        let (mut content, mut reasoning) = (String::new(), String::new());
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            absorb(
                f.feed(ch.encode_utf8(&mut buf)),
                &mut content,
                &mut reasoning,
            );
        }
        absorb(f.flush(), &mut content, &mut reasoning);
        (content, reasoning)
    }

    #[test]
    fn reasoning_split_identical_whole_vs_chunked() {
        let samples = [
            ("<think>reasoning here</think>the answer", false),
            ("<|channel>thought\ndeliberate<channel|>final answer", false),
            ("still reasoning</think>then content", true),
            ("unclosed thinking forever", true),
        ];
        for (text, primed) in samples {
            assert_eq!(
                split_whole(text, primed),
                split_chunked(text, primed),
                "whole-vs-chunked split must match for {text:?} (primed={primed})"
            );
        }
    }

    // Delimiter-dense and multibyte inputs: the chunked non-stream replay must
    // emit the same reasoning as a per-char feed (the streaming shape).
    #[test]
    fn collect_reasoning_chunked_matches_per_char_feed() {
        let python_tags = "<|python_tag|>".repeat(3000);
        let tool_calls = "<tool_call>".repeat(3000);
        // Long enough that 128-byte cuts land inside 3-byte Hangul chars.
        let long_hangul = format!("{}</think>답", "생각 중".repeat(100));
        let samples = [
            (python_tags.as_str(), false),
            (tool_calls.as_str(), false),
            ("생각 중</think>답", true),
            (long_hangul.as_str(), true),
            (
                "<|channel|>analysis<|message|>The user asks 12 + 30. 생각 중.<|end|>\
                 <|start|>assistant<|channel|>final<|message|>42<|return|>",
                false,
            ),
        ];
        for (text, primed) in samples {
            let mut f = if primed {
                StreamFilter::new_primed_open_thinking()
            } else {
                StreamFilter::new()
            };
            let chunked = super::collect_reasoning_chunked(&mut f, text);
            let (_, per_char) = split_chunked(text, primed);
            assert_eq!(
                chunked,
                per_char,
                "chunked vs per-char reasoning must match (primed={primed}, len={})",
                text.len()
            );
        }
        assert_eq!(
            super::extract_reasoning_content("생각 중</think>답", true).as_deref(),
            Some("생각 중")
        );
    }

    // -- video_url block detection ---------------------------

    use crate::server::types::request::{ImageUrl, VideoUrl};
    use crate::server::types::{ContentPart, Message, MessageContent, Role, SamplingParams};

    fn build_request(parts: Vec<ContentPart>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![Message {
                role: Role::User,
                content: MessageContent::Parts(parts),
                name: None,
                tool_call_id: None,
                reasoning: None,
                tool_calls: None,
            }],
            stream: false,
            stream_options: None,
            logprobs: None,
            top_logprobs: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            chat_template_kwargs: None,
            extra_body: None,
            prompt_cache_key: None,
            cache_prompt: None,
            user: None,
            reasoning_effort: None,
            extra_body_fields: serde_json::Map::new(),
            response_format: None,
            params: SamplingParams::default(),
        }
    }

    #[test]
    fn request_has_video_blocks_returns_true_when_video_url_present() {
        let req = build_request(vec![
            ContentPart::Text {
                text: "describe".to_string(),
            },
            ContentPart::VideoUrl {
                video_url: VideoUrl {
                    url: "file:///tmp/clip.mp4".to_string(),
                    fps: None,
                },
            },
        ]);
        assert!(request_has_video_blocks(&req));
    }

    #[test]
    fn request_has_video_blocks_returns_false_for_text_and_image_only() {
        let req = build_request(vec![
            ContentPart::Text {
                text: "describe".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl::new("data:image/png;base64,abc".to_string()),
            },
        ]);
        assert!(!request_has_video_blocks(&req));
    }

    #[test]
    fn request_has_video_blocks_returns_false_for_plain_text() {
        let mut req = build_request(vec![ContentPart::Text {
            text: "hi".to_string(),
        }]);
        // Replace with a plain-string MessageContent to cover the
        // `MessageContent::Text` branch.
        req.messages[0].content = MessageContent::Text("hi".to_string());
        assert!(!request_has_video_blocks(&req));
    }

    // -- no-effective-input rejection (issue #773), exercised at the
    // handler-check boundary rather than the shared helper's own unit tests
    // (see chat_request_tests.rs for the full helper matrix). ------------

    #[test]
    fn chat_completions_handler_check_rejects_empty_messages() {
        let mut req = build_request(vec![]);
        req.messages.clear();
        assert!(!request_has_effective_input(&req));
    }

    #[test]
    fn chat_completions_handler_check_rejects_empty_string_content() {
        let mut req = build_request(vec![]);
        req.messages[0].content = MessageContent::Text(String::new());
        assert!(!request_has_effective_input(&req));
    }

    #[test]
    fn chat_completions_handler_check_accepts_image_only_request() {
        let req = build_request(vec![ContentPart::ImageUrl {
            image_url: ImageUrl::new("data:image/png;base64,abc".to_string()),
        }]);
        assert!(request_has_effective_input(&req));
    }

    #[test]
    fn chat_completions_no_effective_input_error_matches_issue_773_spec() {
        // The handler's early-reject branch must surface HTTP 400,
        // `invalid_request_error`, and this exact message.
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
}

#[cfg(test)]
mod reasoning_format_route_tests {
    use crate::server::ReasoningFormat;
    use crate::server::tool_calls::{clean_structural_tokens, content_with_thinking_block};

    /// One Qwen-style generation with a thinking block, as the model emits it.
    const RAW: &str = "<think>Let me count.</think>The answer is 42.";

    /// The two content forms the route hands to `shape_response`, built the
    /// same way the route builds them so a change to either shows up here
    /// rather than only in a live request.
    fn content_forms(raw: &str) -> (String, String) {
        let answer = clean_structural_tokens(raw);
        let reasoning = super::extract_reasoning_content(raw, false);
        let with_thoughts = content_with_thinking_block(raw, &answer, reasoning.as_deref());
        (answer, with_thoughts)
    }

    #[test]
    fn the_thoughts_form_is_the_answer_with_its_block_restored() {
        let (answer, with_thoughts) = content_forms(RAW);
        assert_eq!(answer, "The answer is 42.");
        assert_eq!(with_thoughts, RAW, "byte-exact for a Qwen-style block");
    }

    #[test]
    fn each_format_places_the_thoughts_where_b10621_does() {
        let (answer, with_thoughts) = content_forms(RAW);
        for (format, expected_content, expected_reasoning) in [
            (
                ReasoningFormat::Auto,
                answer.as_str(),
                Some("Let me count."),
            ),
            (
                ReasoningFormat::DeepSeek,
                answer.as_str(),
                Some("Let me count."),
            ),
            (ReasoningFormat::None, with_thoughts.as_str(), None),
            (
                ReasoningFormat::DeepSeekLegacy,
                with_thoughts.as_str(),
                Some("Let me count."),
            ),
        ] {
            let shaped = crate::server::shape_response(
                format,
                answer.clone(),
                || with_thoughts.clone(),
                super::extract_reasoning_content(RAW, false),
            );
            assert_eq!(shaped.content, expected_content, "{format} content");
            assert_eq!(
                shaped.reasoning_content.as_deref(),
                expected_reasoning,
                "{format} reasoning_content"
            );
        }
    }

    /// Drive a whole generation through the streaming filter one fragment at a
    /// time and rebuild what a `--reasoning-format none` client would see in
    /// `delta.content`, the way the route builds it (#1470).
    fn streamed_content(raw: &str, fragments: usize, primed_close: Option<&'static str>) -> String {
        use crate::server::tool_calls::stream_filter::StreamFilter;
        let mut filter = if primed_close.is_some() {
            StreamFilter::new_primed_open_thinking()
        } else {
            StreamFilter::new()
        };
        let mut echo = super::ThinkingDelimiterEcho::new(primed_close);
        let mut out = String::new();
        let step = raw.len().div_ceil(fragments.max(1));
        let mut start = 0;
        let mut pieces: Vec<&str> = Vec::new();
        while start < raw.len() {
            let mut end = (start + step).min(raw.len());
            while end < raw.len() && !raw.is_char_boundary(end) {
                end += 1;
            }
            pieces.push(&raw[start..end]);
            start = end;
        }
        for piece in pieces {
            let emit = filter.feed(piece);
            out.push_str(&echo.thoughts_in_content(&emit).unwrap_or_default());
            out.push_str(emit.content.as_deref().unwrap_or(""));
        }
        let emit = filter.flush();
        out.push_str(&echo.thoughts_in_content(&emit).unwrap_or_default());
        out.push_str(emit.content.as_deref().unwrap_or(""));
        out
    }

    /// The `--reasoning-format none` stream carries the thinking delimiters,
    /// byte-identically to the non-streaming `message.content` (#1470).
    ///
    /// Before #1470 the `StreamFilter` consumed each delimiter as it matched
    /// it, so `delta.content` carried the thoughts without their tags, which is
    /// the very thing `none` asks for.
    #[test]
    fn a_streamed_none_response_carries_the_thinking_delimiters() {
        let (_, with_thoughts) = content_forms(RAW);
        for fragments in 1..=RAW.len().min(12) {
            assert_eq!(
                streamed_content(RAW, fragments, None),
                with_thoughts,
                "fragments = {fragments}"
            );
        }
    }

    /// The whitespace a model emits between its close marker and its answer is
    /// part of what `--reasoning-format none` keeps, and the streamed form
    /// passes it through verbatim, so the rebuilt non-streaming form has to
    /// carry it too (#1470).
    ///
    /// Caught by real-checkpoint validation: Qwen3 answering `</think>\n\n2
    /// plus 2 equals 4.` streamed 608 bytes against a 606-byte
    /// `message.content`, the two newlines the parser's trim had removed.
    #[test]
    fn the_gap_between_the_close_marker_and_the_answer_survives() {
        const GAPPED: &str = "<think>Let me count.</think>\n\nThe answer is 42.";
        let (answer, with_thoughts) = content_forms(GAPPED);
        assert_eq!(
            answer, "The answer is 42.",
            "the answer itself stays trimmed"
        );
        assert_eq!(with_thoughts, GAPPED, "byte-exact against the generation");
        for fragments in 1..=10 {
            assert_eq!(
                streamed_content(GAPPED, fragments, None),
                with_thoughts,
                "fragments = {fragments}"
            );
        }
    }

    /// Whitespace after the close marker that no answer follows is still part
    /// of the `--reasoning-format none` form (#2464): the stream holds trailing
    /// whitespace back and drops it at the end, so it must resurface as the
    /// post-close gap, spaces included, as `post_close_whitespace` keeps it.
    /// Only the run up to the next marker is the gap.
    #[test]
    fn whitespace_after_the_close_marker_with_no_answer_survives() {
        for raw in [
            "<think>r</think>  \n",
            "<think>r</think>\n  ",
            "<think>r</think>\n \n",
            "<think>r</think>  \nB",
            "<think>r</think>  \nB  ",
            "<think>r</think> <tool_call>{\"name\":\"f\"}</tool_call>B",
            "<think>r</think> <tool_call>{\"name\":\"f\"}</tool_call>  ",
            "<think>r</think><tool_call>{\"name\":\"f\"}</tool_call>  ",
        ] {
            let (_, with_thoughts) = content_forms(raw);
            for fragments in 1..=raw.len() {
                assert_eq!(
                    streamed_content(raw, fragments, None),
                    with_thoughts,
                    "raw = {raw:?}, fragments = {fragments}"
                );
            }
        }
    }

    /// The Gemma 4 family streams its own canonical pair, not the literal
    /// `<|channel>thought` opener the filter consumes (#1470).
    #[test]
    fn a_streamed_gemma_channel_block_carries_the_canonical_markers() {
        const GEMMA: &str = "<|channel>thinking<channel|>the answer";
        let (_, with_thoughts) = content_forms(GEMMA);
        for fragments in 1..=6 {
            assert_eq!(
                streamed_content(GEMMA, fragments, None),
                with_thoughts,
                "fragments = {fragments}"
            );
        }
    }

    /// A prompt-primed block never generates its open marker, so the stream
    /// synthesizes it, exactly as `content_with_thinking_block` does from the
    /// close marker present in the raw text (#1470).
    #[test]
    fn a_primed_block_synthesizes_its_open_marker_in_the_stream() {
        const PRIMED: &str = "Let me count.</think>The answer is 42.";
        let answer = clean_structural_tokens(PRIMED);
        let reasoning = super::extract_reasoning_content(PRIMED, true);
        let with_thoughts = content_with_thinking_block(PRIMED, &answer, reasoning.as_deref());
        for fragments in 1..=8 {
            assert_eq!(
                streamed_content(PRIMED, fragments, Some("</think>")),
                with_thoughts,
                "fragments = {fragments}"
            );
        }
    }

    /// Text with no thinking block gains no delimiters (#1470).
    #[test]
    fn a_streamed_plain_response_gains_no_delimiters() {
        const PLAIN: &str = "just an answer";
        assert_eq!(streamed_content(PLAIN, 3, None), PLAIN);
    }

    /// Kimi K3's think block is always prompt-primed open in practice, so this
    /// mirrors `a_primed_block_synthesizes_its_open_marker_in_the_stream` for
    /// the K3 marker pair (#1743 security review: `canonical_thinking_pair`
    /// had no K3 arm, so the close marker in the streamed form never matched
    /// the non-streaming `with_thoughts` form under `--reasoning-format
    /// none`).
    #[test]
    fn a_primed_k3_think_block_closes_byte_for_byte_in_the_stream() {
        const K3_PRIMED: &str = "let me check the weather<|close|>think<|sep|>the answer";
        let answer = clean_structural_tokens(K3_PRIMED);
        let reasoning = super::extract_reasoning_content(K3_PRIMED, true);
        let with_thoughts = content_with_thinking_block(K3_PRIMED, &answer, reasoning.as_deref());
        assert_eq!(answer, "the answer");
        // The non-streaming form synthesizes the open marker the prompt
        // primed away, exactly as it does for the Qwen-style primed case
        // above; the raw generation never carried it.
        assert_eq!(
            with_thoughts,
            "<|open|>think<|sep|>let me check the weather<|close|>think<|sep|>the answer",
            "the open marker is synthesized, not carried by the raw generation"
        );
        for fragments in 1..=8 {
            assert_eq!(
                streamed_content(K3_PRIMED, fragments, Some("<|close|>think<|sep|>")),
                with_thoughts,
                "fragments = {fragments}"
            );
        }
    }

    #[test]
    fn a_gemma_style_channel_block_keeps_its_delimiters_too() {
        // Reconstructing from the extracted reasoning preserves the Gemma
        // markers, which the raw-text cleaning pass strips out.
        const GEMMA: &str = "<|channel>thinking<channel|>the answer";
        let (answer, with_thoughts) = content_forms(GEMMA);
        assert_eq!(answer, "the answer");
        assert_eq!(with_thoughts, GEMMA);
    }

    #[test]
    fn the_thoughts_form_never_restores_tool_call_syntax() {
        // The whole reason the form is built from the parser's content rather
        // than from the raw text: restoring the raw text would report the same
        // call twice, once as `content` and once as `tool_calls`.
        const WITH_CALL: &str = concat!(
            "<think>I should call it.</think>",
            r#"<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>"#
        );
        let parsed = crate::server::tool_calls::parse_tool_calls(WITH_CALL, None);
        let reasoning = super::extract_reasoning_content(WITH_CALL, false);
        let with_thoughts =
            content_with_thinking_block(WITH_CALL, &parsed.content, reasoning.as_deref());
        assert!(
            with_thoughts.contains("I should call it."),
            "the thoughts must be kept: {with_thoughts:?}"
        );
        assert!(
            !with_thoughts.contains("get_weather"),
            "the tool call must NOT be restored into content: {with_thoughts:?}"
        );
    }

    #[test]
    fn text_without_a_thinking_block_is_identical_under_every_format() {
        const PLAIN: &str = "just an answer";
        let (answer, with_thoughts) = content_forms(PLAIN);
        assert_eq!(answer, with_thoughts);
        for format in [
            ReasoningFormat::Auto,
            ReasoningFormat::None,
            ReasoningFormat::DeepSeek,
            ReasoningFormat::DeepSeekLegacy,
        ] {
            let shaped = crate::server::shape_response(
                format,
                answer.clone(),
                || with_thoughts.clone(),
                super::extract_reasoning_content(PLAIN, false),
            );
            assert_eq!(shaped.content, PLAIN, "{format}");
            assert_eq!(shaped.reasoning_content, None, "{format}");
        }
    }
}
