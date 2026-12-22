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

//! Request-local conversation compaction for the Chat and Messages routes.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::prompt_inspection::count_prompt_tokens;
use super::responses_auto_compact::{
    auto_retry_tokens, auto_summary_tokens, clamp_reasoning_budget, parse_context_management,
};
use super::responses_compact::{generate_prepared_summary, summarize_with_retry};
use crate::server::chat_request::{
    PreparedChatRequest, prepare_chat_request_with_cache_and_video_allowlist,
};
use crate::server::config::ReasoningBudgetOverride;
use crate::server::request_options::resolve_server_max_tokens_with_live;
use crate::server::responses_compaction::{
    CompactionBackend, CompactionError, CompactionItem, CompactionLimits, SUMMARY_INSTRUCTION,
    SummaryPass, compact_history_counted, default_keep_tokens, summary_text,
};
use crate::server::types::request::{ChatCompletionRequest, Message, MessageContent, Role};
use crate::server::types::{ErrorResponse, SamplingParams};
use crate::server::{AppState, LiveSettings};

pub(super) async fn render(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
) -> Result<PreparedChatRequest, ErrorResponse> {
    let scope = crate::server::reasoning_echo::chat_scope(state, live, request);
    let request = crate::server::reasoning_echo::render_request(state, scope.as_ref(), request);
    let mut prepared = render_prompt(state, live, &request).await?;
    if let std::borrow::Cow::Owned(request) = request {
        prepared.render_request = Some(Box::new(request));
    }
    Ok(prepared)
}

async fn render_prompt(
    state: &AppState,
    live: &LiveSettings,
    request: &ChatCompletionRequest,
) -> Result<PreparedChatRequest, ErrorResponse> {
    prepare_chat_request_with_cache_and_video_allowlist(
        &state.chat_template,
        request,
        live.chat_template_kwargs.as_ref(),
        state.prompt_cache.is_some(),
        state.history_boundary_render(),
        state.prefill_assistant(),
        &state.thinking_markers,
        &state.video_dir_allowlist,
    )
    .await
    .map_err(|err| ErrorResponse::new(err.to_string(), "invalid_request_error"))
}

pub(super) fn active_context(state: &AppState) -> usize {
    let context = state.effective_context_size();
    context.min(
        state
            .batch_metrics
            .prompt_admission_bound()
            .or_else(|| state.effective_max_kv_size())
            .unwrap_or(context),
    )
}

pub(super) async fn count_prepared(
    state: &AppState,
    live: &Arc<LiveSettings>,
    prepared: &mut PreparedChatRequest,
) -> Result<usize, CompactionError> {
    if prepared.carries_media() {
        return count_prompt_tokens(state, live, prepared.clone())
            .await
            .map_err(|err| CompactionError::Response(err.into_error_response()));
    }
    if prepared.prompt_token_ids.is_none() {
        prepared.prompt_token_ids = Some(
            crate::server::model_provider::tokenize_prompt_for_generation(
                state.model_provider.prompt_tokenizer_or(&state.tokenizer),
                &prepared.prompt,
            )
            .map_err(|err| CompactionError::InvalidRequest(format!("Tokenization error: {err}")))?,
        );
    }
    Ok(prepared.prompt_token_ids.as_ref().unwrap().len())
}

/// A counted summary prompt, the output budget it reserves, and the window
/// both must fit. Shared by the Chat and Responses compaction backends so
/// their overflow errors report the same figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SummaryFit {
    pub(super) prompt_tokens: usize,
    pub(super) max_tokens: usize,
    pub(super) context: usize,
}

impl SummaryFit {
    pub(super) fn fits(&self) -> bool {
        self.prompt_tokens.saturating_add(self.max_tokens) <= self.context
    }

    /// The refusal for a summary prompt that does not fit, with its figures.
    pub(super) fn overflow_error(&self) -> CompactionError {
        let Self {
            prompt_tokens,
            max_tokens,
            context,
        } = self;
        CompactionError::ContextLengthExceeded(format!(
            "the summary request needs {prompt_tokens} prompt tokens plus {max_tokens} output \
             tokens, above the {context}-token context window; original context preserved"
        ))
    }
}

/// Prepare once and keep the exact prompt selected by compaction for dispatch.
pub(super) async fn prepare_chat_compaction(
    state: &AppState,
    live: &Arc<LiveSettings>,
    request: &mut ChatCompletionRequest,
    budget: &mut ReasoningBudgetOverride,
    groups: Option<&[usize]>,
) -> Result<(PreparedChatRequest, Option<bool>), ErrorResponse> {
    let control = request
        .extra_body_fields
        .get("context_management")
        .or_else(|| request.extra_body.as_ref()?.get("context_management"));
    let threshold = parse_context_management(control)?;
    let disabled = control.is_some_and(|control| control.as_array().is_some_and(Vec::is_empty));
    if !state.can_accept_request() {
        return Err(ErrorResponse::service_unavailable(
            "All slots are busy. Please try again later.",
        ));
    }
    let mut prepared = render(state, live, request).await?;
    if disabled {
        return Ok((prepared, None));
    }
    let context = active_context(state);
    if prepared.carries_media() {
        if state.model_provider.can_check_expanded_prompt() {
            let trigger = threshold
                .filter(|&threshold| threshold < context)
                .filter(|_| has_compaction_boundary(&request.messages, groups))
                .unwrap_or(context);
            prepared.expanded_prompt_check = Some(
                crate::server::model_provider::ExpandedPromptCheck::new(context, trigger),
            );
            return Ok((prepared, None));
        }
        // Dedicated workers perform generation only. Dispatch their original
        // request directly even when a compaction threshold was supplied.
        return Ok((prepared, None));
    }
    let before = match count_prepared(state, live, &mut prepared).await {
        Ok(count) => count,
        // Preserve the dispatcher's fallback to worker-side tokenization
        // when the default preflight could not encode this prompt.
        Err(CompactionError::InvalidRequest(_)) if threshold.is_none() => {
            return Ok((prepared, None));
        }
        Err(error) => return Err(error.into_error_response()),
    };
    if before < threshold.unwrap_or(context).min(context) {
        return Ok((prepared, None));
    }
    match compact(state, live, request, budget, groups, context, before).await {
        Err(CompactionError::NoSplitPoint(_)) if before < context => Ok((prepared, None)),
        result => result.map_err(|error| compaction_error(error, before, context)),
    }
}

pub(super) async fn compact_media_overflow(
    state: &AppState,
    live: &Arc<LiveSettings>,
    request: &mut ChatCompletionRequest,
    budget: &mut ReasoningBudgetOverride,
    groups: Option<&[usize]>,
    check: &crate::server::model_provider::ExpandedPromptCheck,
    before: usize,
) -> Result<(PreparedChatRequest, Option<bool>), ErrorResponse> {
    let (mut prepared, capped) =
        compact(state, live, request, budget, groups, check.context, before)
            .await
            .map_err(|error| compaction_error(error, before, check.context))?;
    if prepared.carries_media() {
        // The retry must pass admission, with the hard context bound as its
        // only trigger. It already passed the compaction threshold once.
        prepared.expanded_prompt_check = Some(
            crate::server::model_provider::ExpandedPromptCheck::new(check.context, check.context),
        );
    }
    Ok((prepared, capped))
}

fn compaction_error(error: CompactionError, before: usize, context: usize) -> ErrorResponse {
    match error {
        CompactionError::NoSplitPoint(reason) => {
            let overflow = crate::server::model_provider::context_exceeded_message(before, context);
            CompactionError::ContextLengthExceeded(format!("{overflow}; {reason}"))
                .into_error_response()
        }
        error => error.into_error_response(),
    }
}

fn has_compaction_boundary(messages: &[Message], groups: Option<&[usize]>) -> bool {
    let mut conversation = group_messages(messages, groups);
    conversation.retain(|item| !item.is_instruction());
    !crate::server::responses_compaction::compaction_boundaries(&conversation).is_empty()
}

async fn compact(
    state: &AppState,
    live: &Arc<LiveSettings>,
    request: &mut ChatCompletionRequest,
    budget: &mut ReasoningBudgetOverride,
    groups: Option<&[usize]>,
    context: usize,
    before: usize,
) -> Result<(PreparedChatRequest, Option<bool>), CompactionError> {
    let backend = ChatCompactionBackend {
        state,
        live,
        template: request,
        context,
        counted: Mutex::new(None),
        fitting_summary: Mutex::new(None),
    };
    let limits = CompactionLimits {
        context_tokens: context,
        keep_tokens: default_keep_tokens(context),
        multi_pass: true,
    };
    // Echo keys match the submitted history. Restore traces before choosing
    // the summary and retained turns, while those prefixes are still intact.
    let scope = crate::server::reasoning_echo::chat_scope(state, live, request);
    let history = crate::server::reasoning_echo::render_request(state, scope.as_ref(), request);
    let outcome = compact_history_counted(
        &backend,
        group_messages(&history.messages, groups),
        limits,
        before,
    )
    .await?;
    let prepared = backend
        .counted
        .into_inner()
        .unwrap()
        .expect("compacted prompt was counted");
    let remaining = context - outcome.tokens_after;
    let max_tokens =
        resolve_server_max_tokens_with_live(&state.config, live, request.params.max_tokens);
    let capped = max_tokens > remaining;
    if capped {
        request.params.max_tokens = Some(remaining);
        clamp_reasoning_budget(budget, remaining);
    }
    Ok((prepared, Some(capped)))
}

/// Anthropic flattens one user message into a primary turn and zero or more
/// tool results. Keep those messages together throughout selection and folding.
#[derive(Clone)]
struct ChatGroup(Vec<Message>);

fn group_messages(messages: &[Message], groups: Option<&[usize]>) -> Vec<ChatGroup> {
    let ungrouped = || {
        messages
            .iter()
            .cloned()
            .map(|message| ChatGroup(vec![message]))
            .collect()
    };
    let Some(groups) = groups else {
        return ungrouped();
    };
    let mut items = Vec::new();
    let (instructions, conversation): (Vec<_>, Vec<_>) = messages
        .iter()
        .cloned()
        .partition(|message| message.role == Role::System);
    // The sizes come from the translator's own walk. Should they ever stop
    // covering the conversation exactly, grouping would drop the leftover
    // messages (or index an empty group), so fall back to one message per
    // item: the call/result bookkeeping in `safe_boundaries` still keeps a
    // tool exchange from being split.
    if groups.contains(&0) || groups.iter().sum::<usize>() != conversation.len() {
        tracing::warn!(
            groups = groups.len(),
            messages = conversation.len(),
            "Messages compaction groups do not cover the conversation; compacting per message"
        );
        return ungrouped();
    }
    items.extend(
        instructions
            .into_iter()
            .map(|message| ChatGroup(vec![message])),
    );
    let mut conversation = conversation.into_iter();
    items.extend(
        groups
            .iter()
            .map(|&size| ChatGroup(conversation.by_ref().take(size).collect())),
    );
    items
}

fn flatten(items: &[ChatGroup]) -> Vec<Message> {
    items
        .iter()
        .flat_map(|item| item.0.iter().cloned())
        .collect()
}

impl CompactionItem for ChatGroup {
    fn is_instruction(&self) -> bool {
        self.0[0].role == Role::System
    }

    fn is_user(&self) -> bool {
        matches!(self.0[0].role, Role::User | Role::Tool)
    }

    fn open_calls<'a>(&'a self, open: &mut HashSet<&'a str>) {
        for message in &self.0 {
            if message.role == Role::Assistant {
                open.extend(
                    message
                        .tool_calls
                        .iter()
                        .flatten()
                        .map(|call| call.id.as_str()),
                );
            }
        }
    }

    fn can_start_tail(&self) -> bool {
        self.0[0].role == Role::User
    }

    fn close_calls(&self, open: &mut HashSet<&str>) -> bool {
        for message in &self.0 {
            if message.role == Role::Tool
                && let Some(id) = message.tool_call_id.as_deref()
            {
                open.remove(id);
            }
        }
        false
    }

    fn preserve_latest_exchange() -> bool {
        true
    }

    fn summary(text: &str) -> Option<Vec<Self>> {
        Some(vec![
            Self(vec![message(
                Role::User,
                "Summarize the earlier conversation.".to_string(),
            )]),
            Self(vec![message(Role::Assistant, summary_text(text)?)]),
        ])
    }
}

fn message(role: Role, text: String) -> Message {
    Message {
        role,
        content: MessageContent::Text(text),
        name: None,
        tool_call_id: None,
        tool_calls: None,
        reasoning: None,
    }
}

struct ChatCompactionBackend<'a> {
    state: &'a AppState,
    live: &'a Arc<LiveSettings>,
    template: &'a ChatCompletionRequest,
    context: usize,
    counted: Mutex<Option<PreparedChatRequest>>,
    fitting_summary: Mutex<Option<PreparedChatRequest>>,
}

impl ChatCompactionBackend<'_> {
    fn summary_request(&self, head: &[ChatGroup]) -> ChatCompletionRequest {
        let mut messages = flatten(head);
        messages.push(message(Role::User, SUMMARY_INSTRUCTION.to_string()));
        let mut kwargs = self
            .live
            .chat_template_kwargs
            .as_ref()
            .map(|kwargs| kwargs.as_map().clone())
            .unwrap_or_default();
        kwargs.remove("reasoning_effort");
        kwargs.remove("reasoning_strength");
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
        kwargs.insert("thinking".to_string(), Value::Bool(false));
        ChatCompletionRequest {
            model: self.template.model.clone(),
            messages,
            stream: false,
            stream_options: None,
            logprobs: None,
            top_logprobs: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            chat_template_kwargs: Some(kwargs),
            extra_body: None,
            prompt_cache_key: None,
            cache_prompt: Some(false),
            // The resolved salt, so a nested `extra_body.cache_salt` on the
            // template request is not dropped with its `extra_body` (#4106).
            // The template already passed request preparation, which refuses
            // a malformed salt, so the error arm is unreachable.
            cache_salt: self.template.resolve_cache_salt().ok().flatten(),
            user: None,
            reasoning_effort: Some("none".to_string()),
            extra_body_fields: Default::default(),
            response_format: None,
            params: SamplingParams {
                temperature: Some(0.0),
                ..SamplingParams::default()
            },
        }
    }
}

impl CompactionBackend<ChatGroup> for ChatCompactionBackend<'_> {
    async fn count(&self, items: &[ChatGroup]) -> Result<usize, CompactionError> {
        let request = ChatCompletionRequest {
            messages: flatten(items),
            ..self.template.clone()
        };
        let mut prepared = render_prompt(self.state, self.live, &request)
            .await
            .map_err(CompactionError::Response)?;
        let count = count_prepared(self.state, self.live, &mut prepared).await?;
        prepared.render_request = Some(Box::new(request));
        *self.counted.lock().unwrap() = Some(prepared);
        Ok(count)
    }

    async fn summarize(&self, head: &[ChatGroup]) -> Result<SummaryPass, CompactionError> {
        let request = self.summary_request(head);
        let summary = auto_summary_tokens(self.context);
        let retry = auto_retry_tokens(self.context, summary);
        let cached = self.fitting_summary.lock().unwrap().take();
        let prepared = match cached {
            Some(prepared) => prepared,
            // `compact_history` checks the fit of every head it summarizes,
            // so this only runs if that order ever changes.
            None => match self.prepare_summary(head).await? {
                (prepared, fit) if fit.fits() => prepared,
                (_, fit) => return Err(fit.overflow_error()),
            },
        };
        summarize_with_retry(summary, (retry > summary).then_some(retry), |budget| {
            let mut request = request.clone();
            request.params.max_tokens = Some(budget);
            generate_prepared_summary(self.state, self.live, request, prepared.clone())
        })
        .await
    }

    async fn summary_fits(&self, head: &[ChatGroup]) -> Result<bool, CompactionError> {
        let (prepared, fit) = self.prepare_summary(head).await?;
        let fits = fit.fits();
        // The binary search selects its last successful probe.
        if fits {
            *self.fitting_summary.lock().unwrap() = Some(prepared);
        }
        Ok(fits)
    }
}

impl ChatCompactionBackend<'_> {
    /// Render and count the summary request for `head`, with its fit against
    /// the window under the largest summary budget.
    async fn prepare_summary(
        &self,
        head: &[ChatGroup],
    ) -> Result<(PreparedChatRequest, SummaryFit), CompactionError> {
        let request = self.summary_request(head);
        // Use server-selected kwargs and no reasoning-echo or KV cache scope.
        let mut prepared = prepare_chat_request_with_cache_and_video_allowlist(
            &self.state.chat_template,
            &request,
            None,
            false,
            crate::server::chat_request::HistoryBoundaryRender::Off,
            false,
            &self.state.thinking_markers,
            &self.state.video_dir_allowlist,
        )
        .await
        .map_err(|err| CompactionError::InvalidRequest(err.to_string()))?;
        let count = count_prepared(self.state, self.live, &mut prepared).await?;
        let budget = auto_retry_tokens(self.context, auto_summary_tokens(self.context));
        let max_tokens =
            resolve_server_max_tokens_with_live(&self.state.config, self.live, Some(budget));
        let fit = SummaryFit {
            prompt_tokens: count,
            max_tokens,
            context: self.context,
        };
        Ok((prepared, fit))
    }
}

#[cfg(test)]
#[path = "chat_compaction_route_tests.rs"]
mod route_tests;
