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

//! One chat turn through the in-process server (issue #2173).
//!
//! [`InProcessServer::chat`] is the streaming `/v1/chat/completions` handler
//! without the SSE writer: it admits and renders the request with
//! [`admit_chat_request`] and [`prepare_chat_generation`], submits it to the
//! model worker with a cancellation flag, splits the token stream into content
//! and reasoning through the server's [`StreamFilter`], parses tool calls at
//! the end with the server's parsers, records the reasoning re-echo entry
//! (#2110) and submits the next-turn prompt-cache warm-up (#1144). What it
//! hands back instead of SSE frames is [`ChatDelta`] callbacks and a
//! [`ChatTurn`] summary.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, anyhow};

use super::InProcessServer;
use crate::server::GenerationResult;
use crate::server::batch::RequestPriority;
use crate::server::config::PromptCacheRequestContext;
use crate::server::reasoning_format::ReasoningFormat;
use crate::server::routes::chat::submit_next_turn_warmup;
use crate::server::routes::chat_generation::{
    ChatGeneration, admit_chat_request, prepare_chat_generation,
};
use crate::server::tool_calls;
use crate::server::tool_calls::stream_filter::FilterOutput;
use crate::server::types::{ChatCompletionRequest, CompletionRequest, ErrorResponse};
use crate::server::{LiveSettings, ServerConfig, ServerGenerateOptions};

/// A piece of a streamed assistant turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatDelta<'a> {
    /// Text for the content channel.
    Content(&'a str),
    /// Text for the reasoning channel (the model's thinking block).
    Reasoning(&'a str),
}

/// A tool call the server's parsers found in the turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurnToolCall {
    /// Function name.
    pub name: String,
    /// Arguments as a JSON string.
    pub arguments: String,
}

/// What one chat turn produced.
#[derive(Debug)]
pub struct ChatTurn {
    /// Everything the content channel received, as streamed.
    pub content: String,
    /// Everything the reasoning channel received, or `None` when empty.
    pub reasoning: Option<String>,
    /// Tool calls parsed from the turn (only when the request declared tools).
    pub tool_calls: Vec<ChatTurnToolCall>,
    /// OpenAI finish reason (`stop`, `length`, `tool_calls`, ...).
    pub finish_reason: String,
    /// Whether the caller's cancellation flag stopped the turn early.
    pub cancelled: bool,
    /// The worker's own result: token ids, counts and timings.
    pub result: GenerationResult,
}

/// Parse a chat request from its `/v1/chat/completions` JSON body. The CLI
/// builds its requests as JSON so every flag it maps lands on the request
/// field a client would set, through the same deserializer.
pub fn chat_request_from_json(body: serde_json::Value) -> Result<ChatCompletionRequest> {
    serde_json::from_value(body).map_err(|e| anyhow!("invalid chat request: {e}"))
}

/// Parse a raw completion request from its `/v1/completions` JSON body, the
/// form `--no-chat-template` sends.
pub fn completion_request_from_json(body: serde_json::Value) -> Result<CompletionRequest> {
    serde_json::from_value(body).map_err(|e| anyhow!("invalid completion request: {e}"))
}

fn error_to_anyhow(err: ErrorResponse) -> anyhow::Error {
    anyhow!("{}", err.error.message)
}

/// Content and reasoning collected while a turn streams.
struct TurnText {
    raw: String,
    content: String,
    reasoning: String,
}

impl TurnText {
    fn deliver<F: FnMut(ChatDelta<'_>)>(&mut self, emit: FilterOutput, on_delta: &mut F) {
        if let Some(text) = emit.reasoning.as_deref()
            && !text.is_empty()
        {
            self.reasoning.push_str(text);
            on_delta(ChatDelta::Reasoning(text));
        }
        if let Some(text) = emit.content.as_deref()
            && !text.is_empty()
        {
            self.content.push_str(text);
            on_delta(ChatDelta::Content(text));
        }
    }
}

/// The reasoning the re-echo store (#2110) may keep for a finished turn. The
/// streaming handler adds to its echo buffer only the reasoning it sent as
/// `reasoning_content`, so under `--reasoning-format none` (thoughts stay in
/// `content`) nothing is stored. The in-process turn always collects the
/// reasoning channel for the terminal, so it applies the same rule here.
fn echoed_reasoning(format: ReasoningFormat, reasoning: &str) -> &str {
    if format.emits_reasoning_content() {
        reasoning
    } else {
        ""
    }
}

/// The parsed tool calls a turn reports: all of them, or only the function a
/// `tool_choice` names, as the streaming handler emits them.
fn select_tool_calls(
    parsed: Vec<tool_calls::ParsedToolCall>,
    specific: Option<&str>,
) -> Vec<ChatTurnToolCall> {
    parsed
        .into_iter()
        .filter(|call| specific.is_none_or(|name| call.name == name))
        .map(|call| ChatTurnToolCall {
            name: call.name,
            arguments: call.arguments,
        })
        .collect()
}

/// The finish reason a turn reports: `tool_calls` once a call reached the
/// caller, except at the output limit, which stays `length` as on the
/// streaming and non-streamed routes. A reply cut off inside a call keeps
/// that call with arguments that may not be complete JSON (#4019), and
/// `length` is what tells the caller so.
fn turn_finish_reason(generated: String, has_calls: bool) -> String {
    if has_calls && generated != "length" {
        "tool_calls".to_string()
    } else {
        generated
    }
}

/// Whether a turn's end updates server state for the next turn: the
/// reasoning re-echo record (#2110) and the next-turn warm-up (#1144). Both
/// follow the streaming handler, so only a turn that finished without being
/// cancelled and without tool calls counts.
fn records_turn_end(cancelled: bool, finish_reason: &str) -> bool {
    !cancelled && finish_reason != "tool_calls"
}

/// The worker options for a raw completion, built as the `/v1/completions`
/// route builds them: no tool-shaped prompt, no thinking priming (the prompt
/// is not chat-rendered, so the model must open its own thinking block), and
/// the prompt-cache context the caller resolved from the server-wide switch.
fn completion_options(
    request: &CompletionRequest,
    config: &ServerConfig,
    live: &LiveSettings,
    prompt_cache_ctx: Option<PromptCacheRequestContext>,
) -> ServerGenerateOptions {
    let mut options = crate::server::routes::chat::build_generate_options_with_live(
        &request.params,
        config,
        live,
        false,
    );
    options.thinking_enter_block_on_start = false;
    options.prompt_cache_ctx = prompt_cache_ctx;
    options
}

fn passthrough(token: &str) -> FilterOutput {
    FilterOutput {
        content: Some(token.to_string()),
        reasoning: None,
        suppressed_positions: 0,
        consumed_positions: 1,
        thinking_open: None,
        thinking_close: None,
        post_thinking_gap: None,
    }
}

impl InProcessServer {
    /// Run one chat turn and stream its text through `on_delta`.
    ///
    /// Setting `cancel` stops the turn through the worker's cancellation path
    /// (the one a disconnected HTTP client triggers); the turn then returns
    /// with [`ChatTurn::cancelled`] set and whatever text it produced.
    pub fn chat<F>(
        &self,
        mut request: ChatCompletionRequest,
        cancel: Arc<AtomicBool>,
        mut on_delta: F,
    ) -> Result<ChatTurn>
    where
        F: FnMut(ChatDelta<'_>),
    {
        let state = self.state();
        if let Some(reason) = self.chat_unavailable_reason() {
            anyhow::bail!(reason);
        }
        let admission = self
            .runtime()
            .block_on(admit_chat_request(state, &mut request))
            .map_err(error_to_anyhow)?;
        let live = admission.live.clone();
        let generation = self
            .runtime()
            .block_on(prepare_chat_generation(
                state,
                &request,
                RequestPriority::Normal,
                admission,
                None,
            ))
            .map_err(error_to_anyhow)?;
        let ChatGeneration {
            render_request,
            echo_scope,
            prepared,
            options,
            warmup_ctx,
            primed_open_thinking,
            echo_prefill,
            ..
        } = generation;

        let skip_chat_parsing = state.config.skip_chat_parsing;
        let parse_tools = !skip_chat_parsing && tool_calls::should_parse_tool_calls(&request);
        // The configuration a non-streamed reply is replayed with (#4082):
        // primed state, `<answer>` wrapper (#2394), tools when calls are
        // parsed, and a visible assistant prefill's started content.
        let mut filter = crate::server::tool_calls::ReplyFilterConfig::new(
            request.tools.as_deref().filter(|_| parse_tools),
            primed_open_thinking,
        )
        .with_answer_wrapper(tool_calls::answer_wrapper_enabled(&state.tokenizer))
        .with_content_started(prepared.continues_content())
        .stream_filter();
        let mut text = TurnText {
            raw: String::new(),
            content: String::new(),
            reasoning: String::new(),
        };
        if let Some(prefill) = echo_prefill.as_deref() {
            text.deliver(passthrough(prefill), &mut on_delta);
        }
        // Qwen4 (#3796): only a thinking marker its control token produced
        // switches channel, as on the HTTP routes; a marker the reply spells
        // with ordinary pieces is text. The final tool-call parse reads the
        // reply with those spelled markers masked.
        let think_controls = crate::server::qwen4_output_markers::stream_controls(
            crate::server::qwen4_output_markers::ThinkControls::for_state(state).as_ref(),
            options.stop_sequences.as_deref(),
        );
        let mut raw_controls: Vec<std::ops::Range<usize>> = Vec::new();
        let reservation = state.model_provider.reserve_single_stream_queue_slot()?;
        let result = state
            .model_provider
            .generate_streaming_with_meta_reserved_live(
                prepared.prompt,
                options,
                prepared.image_data,
                prepared.audio_data,
                prepared.videos,
                prepared.media,
                reservation,
                cancel.clone(),
                &live,
                |token, meta, _logprobs| {
                    if parse_tools {
                        if let Some(range) = think_controls.as_ref().and_then(|controls| {
                            controls.marker_range(&token, meta.token_id, text.raw.len())
                        }) {
                            crate::server::qwen4_output_markers::append_structural_range(
                                &mut raw_controls,
                                range,
                            );
                        }
                        text.raw.push_str(&token);
                    }
                    let emit = if skip_chat_parsing {
                        passthrough(&token)
                    } else {
                        crate::server::qwen4_output_markers::feed_with_provenance(
                            think_controls.as_ref(),
                            &mut filter,
                            &token,
                            meta.token_id,
                        )
                    };
                    text.deliver(emit, &mut on_delta);
                },
                |_prefill| {},
            )?;
        if !skip_chat_parsing {
            text.deliver(filter.flush(), &mut on_delta);
        }

        let mut finish_reason = result.finish_reason.clone();
        let mut calls = Vec::new();
        if parse_tools {
            let shaping = crate::server::qwen4_output_markers::ShapingText::from_control_ranges(
                think_controls.as_ref(),
                &text.raw,
                &raw_controls,
            );
            let _scope = shaping.parse_scope();
            // A named `tool_choice` binds the parse only to the chosen
            // function's calls, as on the HTTP routes (#4084).
            let config =
                tool_calls::ReplyFilterConfig::new(request.tools.as_deref(), primed_open_thinking)
                    .with_specific_function(
                        request
                            .tool_choice
                            .as_ref()
                            .and_then(|choice| choice.specific_function()),
                    );
            let mut parsed = tool_calls::parse_tool_calls_only(&shaping.text, &config).0;
            shaping.unmask_parsed(&mut parsed);
            if parsed.has_tool_calls() {
                let specific = request
                    .tool_choice
                    .as_ref()
                    .and_then(|choice| choice.specific_function());
                calls = select_tool_calls(parsed.tool_calls, specific);
                finish_reason = turn_finish_reason(finish_reason, !calls.is_empty());
            }
        }

        let cancelled = cancel.load(Ordering::Acquire);
        if records_turn_end(cancelled, &finish_reason) {
            let mut stored_reasoning = None;
            let echoed = echoed_reasoning(state.config.reasoning_format, &text.reasoning);
            if let Some(scope) = echo_scope.as_ref()
                && state
                    .reasoning_echo
                    .record(scope, &request.messages, &text.content, echoed)
            {
                stored_reasoning = Some(echoed.to_string());
            }
            if let Some(ctx) = warmup_ctx.as_ref()
                && !crate::server::prompt_cache::boundary_snapshot_disabled()
                && !tool_calls::should_parse_tool_calls(&request)
            {
                submit_next_turn_warmup(
                    state,
                    &live,
                    &render_request,
                    ctx,
                    &text.content,
                    stored_reasoning.as_deref(),
                );
            }
        }

        Ok(ChatTurn {
            reasoning: (!text.reasoning.is_empty()).then_some(text.reasoning),
            content: text.content,
            tool_calls: calls,
            finish_reason,
            cancelled,
            result,
        })
    }

    /// Run one raw completion (`/v1/completions`, no chat template) and
    /// stream its text through `on_delta` as content. Used by
    /// `--no-chat-template`, which asks for the prompt verbatim. Direct Rust
    /// callers use the same single-prompt validation as both HTTP front-ends.
    pub fn complete<F>(
        &self,
        request: CompletionRequest,
        cancel: Arc<AtomicBool>,
        mut on_delta: F,
    ) -> Result<ChatTurn>
    where
        F: FnMut(ChatDelta<'_>),
    {
        let prompt = request
            .prompt
            .single_prompt()
            .map_err(anyhow::Error::msg)?
            .to_owned();
        let state = self.state();
        if let Some(reason) = self.chat_unavailable_reason() {
            anyhow::bail!(reason);
        }
        let live = state.live();
        // Same resolution as the HTTP route (#4106): a nested
        // `extra_body.cache_salt` counts, and a malformed one is an error
        // rather than an unsalted request.
        let cache_salt = request.resolve_cache_salt()?;
        let options = completion_options(
            &request,
            &state.config,
            &live,
            crate::server::routes::chat::build_raw_prompt_cache_context(
                state,
                None,
                cache_salt.as_ref(),
            ),
        );
        let mut text = TurnText {
            raw: String::new(),
            content: String::new(),
            reasoning: String::new(),
        };
        let reservation = state.model_provider.reserve_single_stream_queue_slot()?;
        let result = state
            .model_provider
            .generate_streaming_with_logprobs_cancellable_videos_declared_reserved_live_with_prefill(
                prompt,
                options,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Default::default(),
                reservation,
                cancel.clone(),
                &live,
                |token, _logprobs| text.deliver(passthrough(&token), &mut on_delta),
                |_prefill| {},
            )?;
        Ok(ChatTurn {
            content: text.content,
            reasoning: None,
            tool_calls: Vec::new(),
            finish_reason: result.finish_reason.clone(),
            cancelled: cancel.load(Ordering::Acquire),
            result,
        })
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "completion_prompt_tests.rs"]
mod completion_prompt_tests;
