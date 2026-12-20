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

//! `POST /v1/responses/compact` and `POST /responses/compact` (issue #2397).
//!
//! The handler expands any capsule already in `input`, then hands the history
//! to [`compact_history`] with a [`ResponsesCompactionBackend`]: token counts
//! run the `/v1/responses/input_tokens` render and count, and the summary is
//! one non-streaming generation on the worker path `/v1/responses` uses. The
//! answer is `{id, object: "response.compaction", output, usage}`, where
//! `output` is the kept instructions, the retained items and one `compaction`
//! item, and `usage` counts the summary pass. Nothing is stored.

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use futures::StreamExt;
use serde_json::{Value, json};

use super::chat::{
    build_generate_options_with_live, build_prompt_cache_request_context,
    is_prompt_primed_open_thinking,
};
use super::chat_compaction::SummaryFit;
use super::prompt_inspection::{count_prompt_tokens, render_chat_prompt};
use super::responses_compact_media::MediaCache;
use crate::server::request_options::resolve_server_max_tokens_with_live;
use crate::server::responses_compaction::{
    CompactionBackend, CompactionError, CompactionLimits, DEFAULT_SUMMARY_TOKENS,
    MAX_SUMMARY_TOKENS, SUMMARY_INSTRUCTION, SummaryPass, compact_history, compaction_item,
    default_keep_tokens, encode_capsule, input_item_to_json, resolve_compaction,
};
use crate::server::responses_translator::responses_request_to_chat;
use crate::server::responses_translator::{OutboundContext, build_response_object};
use crate::server::streaming_responses::{
    ResponseStreamEmitter, ResponseStreamSender, responses_sse_channel_resumable,
};
use crate::server::tool_calls;
use crate::server::types::ErrorResponse;
use crate::server::types::request::ChatCompletionRequest;
use crate::server::types::responses_request::{
    CreateResponseRequest, ResponseInput, ResponseInputContent, ResponseInputItem,
    ResponseInputRole, ResponseReasoningConfig,
};
use crate::server::types::responses_response::{
    ResponseCompactionItem, ResponseErrorBody, ResponseOutputItem, ResponseStatus,
};
use crate::server::types::responses_stream::ResponseStreamEvent;
use crate::server::{AppState, LiveSettings};

/// POST /v1/responses/compact and POST /responses/compact
pub async fn compact_response(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    if let Some(response) = super::chat_not_available(&state) {
        return response.into_response();
    }
    match compact(&state, body).await {
        Ok(body) => Json(body).into_response(),
        Err(err) => err.into_error_response().into_response(),
    }
}

async fn compact(state: &AppState, body: Value) -> Result<Value, CompactionError> {
    let invalid = |message: String| CompactionError::InvalidRequest(message);
    // `keep_tokens` is the one compact-only field; the rest of the body parses
    // as a Responses request. Read it alone so a large body is not cloned.
    let keep_tokens: Option<usize> = match body.get("keep_tokens") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            serde_json::from_value(value.clone())
                .map_err(|err| invalid(format!("Invalid request: keep_tokens: {err}")))?,
        ),
    };
    let request: CreateResponseRequest =
        serde_json::from_value(body).map_err(|err| invalid(format!("Invalid request: {err}")))?;
    // The route is itself the compaction request; a `compaction_trigger`
    // item in its input would only reach the translator as a rendering error.
    if request.input.contains_compaction_trigger() {
        return Err(invalid(
            "compaction_trigger belongs on /v1/responses; POST /v1/responses/compact takes \
             the history alone"
                .to_string(),
        ));
    }
    // `POST /v1/responses/compact` is never streamed, while the
    // `compaction_trigger` item on `/v1/responses` answers on either arm.
    if request.stream {
        return Err(invalid(
            "compaction is not streamed; omit stream".to_string(),
        ));
    }
    let answer = compact_core(state, request, keep_tokens).await?;
    Ok(answer.into_json())
}

/// What one compaction produced, before it is rendered as JSON or as a
/// streamed response (issue #2523).
pub(crate) struct CompactionAnswer {
    /// The retained instructions and items, then the capsule, already in
    /// replay form so the JSON and the streamed arms share one shape.
    pub output: Vec<Value>,
    pub summary: SummaryPass,
    /// The model id the answer names, read from the live state.
    pub summary_model: String,
    pub tokens_before: usize,
    pub tokens_after: usize,
    /// The capsule id and encrypted content, kept apart so the streamed arm
    /// can open and close the `compaction` item by identity.
    pub capsule: ResponseCompactionItem,
}

impl CompactionAnswer {
    /// The `response.compaction` body `POST /v1/responses/compact` answers.
    pub fn into_json(self) -> Value {
        json!({
            "id": format!("resp_{}", uuid::Uuid::new_v4().simple()),
            "object": "response.compaction",
            "created_at": crate::server::clock::unix_seconds_now(),
            "model": self.summary_model,
            "output": self.output,
            "usage": {
                "input_tokens": self.summary.prompt_tokens,
                "input_tokens_details": {"cached_tokens": self.summary.cached_tokens},
                "output_tokens": self.summary.completion_tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": self.summary.prompt_tokens + self.summary.completion_tokens,
            },
        })
    }
}

/// The compaction itself, once the body is parsed: shared by
/// `POST /v1/responses/compact` and the `/v1/responses`
/// `compaction_trigger` answer (issue #2523).
async fn compact_core(
    state: &AppState,
    mut request: CreateResponseRequest,
    keep_tokens: Option<usize>,
) -> Result<CompactionAnswer, CompactionError> {
    let invalid = |message: String| CompactionError::InvalidRequest(message);
    if request.previous_response_id.is_some() || request.conversation.is_some() {
        return Err(invalid(
            "compaction takes the full history in input; previous_response_id and \
             conversation are not accepted here"
                .to_string(),
        ));
    }
    let summary_tokens = request.max_output_tokens.unwrap_or(DEFAULT_SUMMARY_TOKENS);
    if !(1..=MAX_SUMMARY_TOKENS).contains(&summary_tokens) {
        return Err(invalid(format!(
            "max_output_tokens must be between 1 and {MAX_SUMMARY_TOKENS}"
        )));
    }
    if keep_tokens == Some(0) {
        return Err(invalid("keep_tokens must be > 0".to_string()));
    }

    let input = std::mem::replace(&mut request.input, ResponseInput::Items(Vec::new()));
    let items = resolve_compaction(input.into_items())
        .map_err(|err| invalid(format!("invalid compaction item: {err}")))?;
    let context_tokens = state.effective_context_size();
    let limits = CompactionLimits {
        context_tokens,
        keep_tokens: keep_tokens.unwrap_or_else(|| default_keep_tokens(context_tokens)),
        // Explicit compaction takes one window and summarizes it in one pass.
        multi_pass: false,
    };
    let live = state.live();
    let backend = ResponsesCompactionBackend {
        state,
        live: &live,
        template: &request,
        summary_tokens,
        // A summary cut at the requested budget is refused, not retried.
        retry_tokens: None,
        media: MediaCache::default(),
        fitting_summary: Default::default(),
    };
    let outcome = compact_history(&backend, items, limits).await?;

    let summary = outcome.summary.text.trim();
    let capsule = compaction_item(encode_capsule(summary, &outcome.retained));
    let mut output: Vec<Value> = outcome
        .instructions
        .iter()
        .chain(&outcome.retained)
        .map(input_item_to_json)
        .collect();
    output.push(json!({
        "type": "compaction",
        "id": capsule.id,
        "encrypted_content": capsule.encrypted_content,
    }));
    validate_replay_size(
        &output,
        state.display_model_id(),
        crate::server::app::main_json_body_limit_bytes(),
    )?;
    tracing::info!(
        input_tokens_before = outcome.tokens_before,
        input_tokens_after = outcome.tokens_after,
        "Responses compaction answered"
    );
    Ok(CompactionAnswer {
        output,
        summary: outcome.summary,
        summary_model: state.display_model_id().to_string(),
        tokens_before: outcome.tokens_before,
        tokens_after: outcome.tokens_after,
        capsule,
    })
}

/// Answer a `/v1/responses` request whose input ends with a
/// `compaction_trigger` (issue #2523).
///
/// The trigger asks for the history above it to be summarized instead of
/// answered, so the response carries exactly one `compaction` item and no
/// generated item, and `usage` describes the summary pass. Both arms send the
/// same object; only the transport differs. Nothing is stored, matching
/// `POST /v1/responses/compact`.
pub(crate) async fn compaction_trigger_response(
    state: AppState,
    mut request: CreateResponseRequest,
) -> Response {
    if let Err(message) = request.input.strip_compaction_trigger() {
        return ErrorResponse::new(message, "invalid_request_error").into_response();
    }
    // A trigger is a compaction request, so it takes the compact route's
    // inputs: the full history in `input`, and no id to chain from.
    if request.previous_response_id.is_some() || request.conversation.is_some() {
        return ErrorResponse::new(
            "compaction_trigger takes the full history in input; previous_response_id and \
             conversation are not accepted with it",
            "invalid_request_error",
        )
        .into_response();
    }
    // The answer is computed in the request and never stored, so a
    // background job or a stored response would promise an id nothing can
    // retrieve later.
    if request.background == Some(true) {
        return ErrorResponse::new(
            "compaction_trigger is answered synchronously; background is not accepted with it",
            "invalid_request_error",
        )
        .into_response();
    }
    if request.input.clone().into_items().is_empty() {
        return ErrorResponse::new(
            "compaction_trigger needs a history to summarize; input was empty",
            "invalid_request_error",
        )
        .into_response();
    }
    let response_id = format!("resp_{}", uuid::Uuid::new_v4().simple());
    let created_at = crate::server::clock::unix_seconds_now() as f64;
    if request.stream {
        return stream_compaction_answer(state, request, response_id, created_at);
    }
    // `keep_tokens` is a `/compact`-only field; a trigger uses the default
    // retention the automatic path uses.
    let answer = match compact_core(&state, request.clone(), None).await {
        Ok(answer) => answer,
        Err(err) => return err.into_error_response().into_response(),
    };
    log_trigger_answer(&answer, false);
    // The item is the whole answer, so the retained turns the JSON
    // `/compact` body lists stay inside the capsule.
    let item = ResponseOutputItem::Compaction(answer.capsule.clone());
    let completed = compaction_response_object(
        &state,
        &request,
        TriggerFrame {
            response_id,
            created_at,
            status: ResponseStatus::Completed,
            completed_at: Some(crate::server::clock::unix_seconds_now() as f64),
        },
        Some(&answer),
        vec![item],
    );
    Json(completed).into_response()
}

fn log_trigger_answer(answer: &CompactionAnswer, stream: bool) {
    tracing::info!(
        input_tokens_before = answer.tokens_before,
        input_tokens_after = answer.tokens_after,
        stream,
        "Responses compaction_trigger answered"
    );
}

/// The identity and state of one `response` object a trigger emits. Every
/// event of one stream shares the id and creation time.
struct TriggerFrame {
    response_id: String,
    created_at: f64,
    status: ResponseStatus,
    completed_at: Option<f64>,
}

/// The `response` object a trigger answers with, in either arm. `answer` is
/// `None` before the summary pass has run, which reports zero usage.
fn compaction_response_object(
    state: &AppState,
    request: &CreateResponseRequest,
    frame: TriggerFrame,
    answer: Option<&CompactionAnswer>,
    output: Vec<ResponseOutputItem>,
) -> crate::server::types::responses_response::ResponseObject {
    let usage = |pick: fn(&SummaryPass) -> usize| answer.map(|a| pick(&a.summary)).unwrap_or(0);
    let mut response = build_response_object(OutboundContext {
        tool_names: None,
        timings: None,
        response_id: frame.response_id,
        model_id: state.display_model_id().to_string(),
        created_at: frame.created_at,
        completed_at: frame.completed_at.unwrap_or(0.0),
        status: frame.status,
        prompt_tokens: usage(|s| s.prompt_tokens),
        completion_tokens: usage(|s| s.completion_tokens),
        cached_tokens: usage(|s| s.cached_tokens),
        reasoning_tokens: 0,
        text: String::new(),
        reasoning_text: None,
        parsed_tool_calls: None,
        max_tool_calls: None,
        request,
        error: None,
        incomplete_reason: None,
        finish_reason: "stop".to_string(),
    });
    response.output = output;
    response
}

/// The streamed arm of [`compaction_trigger_response`].
///
/// The event order matches the generation path: `response.created` and
/// `response.in_progress` go out before the summary pass runs, so a client or
/// proxy idle timeout sees the stream open (and the keepalive pings) during a
/// long summary instead of a silent connection. The item's `.added`/`.done`
/// and `response.completed` follow it; a failed pass ends the stream with
/// `response.failed` carrying the same error the JSON arm answers.
fn stream_compaction_answer(
    state: AppState,
    request: CreateResponseRequest,
    response_id: String,
    created_at: f64,
) -> Response {
    let (sender, stream, _, keepalive) =
        responses_sse_channel_resumable(8, state.config.sse_ping_interval, None);
    let (stream_lifetime, mut disconnected) = tokio::sync::oneshot::channel::<()>();
    let stream = stream.map(move |frame| {
        // Keep the sender alive for exactly the lifetime of the response body.
        let _lifetime = &stream_lifetime;
        frame
    });
    tokio::spawn(async move {
        let mut emitter = ResponseStreamEmitter::new();
        let frame = |status, completed_at| TriggerFrame {
            response_id: response_id.clone(),
            created_at,
            status,
            completed_at,
        };
        let created = compaction_response_object(
            &state,
            &request,
            frame(ResponseStatus::InProgress, None),
            None,
            Vec::new(),
        );
        let opening = vec![
            ResponseStreamEvent::Created {
                sequence_number: emitter.next_seq(),
                response: created.clone(),
            },
            ResponseStreamEvent::InProgress {
                sequence_number: emitter.next_seq(),
                response: created,
            },
        ];
        send_events(&sender, opening).await;
        let result = tokio::select! {
            biased;
            _ = &mut disconnected => return,
            result = compact_core(&state, request.clone(), None) => result,
        };
        let closing = match result {
            Ok(answer) => {
                log_trigger_answer(&answer, true);
                let item = ResponseOutputItem::Compaction(answer.capsule.clone());
                let completed = compaction_response_object(
                    &state,
                    &request,
                    frame(
                        ResponseStatus::Completed,
                        Some(crate::server::clock::unix_seconds_now() as f64),
                    ),
                    Some(&answer),
                    vec![item.clone()],
                );
                vec![
                    ResponseStreamEvent::OutputItemAdded {
                        sequence_number: emitter.next_seq(),
                        output_index: 0,
                        item: item.clone(),
                    },
                    ResponseStreamEvent::OutputItemDone {
                        sequence_number: emitter.next_seq(),
                        output_index: 0,
                        item,
                    },
                    ResponseStreamEvent::Completed {
                        sequence_number: emitter.next_seq(),
                        timings: completed.timings.clone(),
                        response: completed,
                    },
                ]
            }
            Err(err) => {
                let detail = err.into_error_response().error;
                let error_type = if detail.error_type == "invalid_request_error" {
                    "invalid_request_error"
                } else {
                    "server_error"
                };
                let mut failed = compaction_response_object(
                    &state,
                    &request,
                    frame(ResponseStatus::Failed, None),
                    None,
                    Vec::new(),
                );
                failed.error = Some(ResponseErrorBody {
                    error_type: Some(error_type),
                    code: detail.code.unwrap_or_else(|| detail.error_type.clone()),
                    message: detail.message,
                });
                vec![ResponseStreamEvent::Failed {
                    sequence_number: emitter.next_seq(),
                    response: failed,
                }]
            }
        };
        send_events(&sender, closing).await;
    });
    crate::server::streaming::sse_response(stream, keepalive)
}

/// Send `events` in order off the async worker: `send_event` blocks on a
/// full channel.
async fn send_events(sender: &ResponseStreamSender, events: Vec<ResponseStreamEvent>) {
    let sender = sender.clone();
    let _ = tokio::task::spawn_blocking(move || {
        for event in &events {
            if sender.send_event(event).is_err() {
                break;
            }
        }
    })
    .await;
}

/// The retained items appear both in plain output and in the version-1
/// capsule. Refuse an output the same server would reject on immediate replay.
pub(crate) fn validate_replay_size(
    output: &[Value],
    model: &str,
    limit: usize,
) -> Result<(), CompactionError> {
    #[derive(serde::Serialize)]
    struct Replay<'a> {
        model: &'a str,
        input: &'a [Value],
    }
    let bytes = crate::server::store_budget::serialized_json_len_saturating(&Replay {
        model,
        input: output,
    });
    if bytes > limit {
        return Err(CompactionError::InvalidRequest(format!(
            "compacted output needs {bytes} bytes to replay, above the {limit}-byte request limit; reduce retained media or keep_tokens. Original context preserved"
        )));
    }
    Ok(())
}

/// [`CompactionBackend`] on the `/v1/responses` render, count and worker path.
///
/// `template` supplies everything but `input` (model, `instructions`, tools,
/// sampling), so a count renders exactly what `/v1/responses` would.
///
/// Used by: `POST /v1/responses/compact`; the phase-B automatic compaction
/// hook on `/v1/responses` reuses it.
pub(crate) struct ResponsesCompactionBackend<'a> {
    pub state: &'a AppState,
    pub live: &'a std::sync::Arc<LiveSettings>,
    pub template: &'a CreateResponseRequest,
    /// Requested summary output budget.
    pub summary_tokens: usize,
    /// Budget of the one retry a summary cut at `summary_tokens` gets, when
    /// above it (automatic compaction); `None` refuses the cut summary.
    pub retry_tokens: Option<usize>,
    /// Images read once for every render of this compaction.
    pub media: MediaCache,
    pub fitting_summary: std::sync::Mutex<
        Option<(
            ChatCompletionRequest,
            crate::server::chat_request::PreparedChatRequest,
        )>,
    >,
}

impl ResponsesCompactionBackend<'_> {
    fn translate(
        &self,
        request: &CreateResponseRequest,
    ) -> Result<ChatCompletionRequest, CompactionError> {
        responses_request_to_chat(request, None, None)
            .map(|translated| translated.chat_request)
            .map_err(|err| CompactionError::InvalidRequest(err.to_string()))
    }

    async fn localized_items(
        &self,
        items: &[ResponseInputItem],
    ) -> Result<Vec<ResponseInputItem>, CompactionError> {
        // Admission must precede the cache's first fetch, just as it precedes
        // media acquisition in the ordinary input-token route.
        let chat = self.translate(&self.request_with(items.to_vec()))?;
        if let Some(error) = crate::server::media_capability_rejection(
            &chat,
            self.state.media_support,
            self.state.display_model_id(),
        ) {
            return Err(CompactionError::Response(error));
        }
        super::chat::validate_chat_tool_inputs(&chat).map_err(CompactionError::InvalidRequest)?;
        crate::server::media::validate_image_count(
            chat.image_urls().len(),
            crate::server::media::current_image_input_limits(),
        )
        .map_err(|error| CompactionError::InvalidRequest(error.to_string()))?;
        Ok(self.media.localize(items).await)
    }

    fn request_with(&self, items: Vec<ResponseInputItem>) -> CreateResponseRequest {
        let mut request = self.template.clone();
        request.input = ResponseInput::Items(items);
        request.store = Some(false);
        request
    }

    /// The retry budget when a summary cut at `summary_tokens` is retried.
    fn retry_budget(&self) -> Option<usize> {
        self.retry_tokens
            .filter(|&retry_tokens| retry_tokens > self.summary_tokens)
    }

    /// The summary pass for `head`: [`SUMMARY_INSTRUCTION`] appended, as one
    /// deterministic, tool-free, thinking-free request of at most
    /// `max_tokens` output tokens.
    async fn summary_request(
        &self,
        head: &[ResponseInputItem],
        max_tokens: usize,
    ) -> Result<ChatCompletionRequest, CompactionError> {
        let mut items = self.localized_items(head).await?;
        items.push(ResponseInputItem::Message {
            role: ResponseInputRole::User,
            content: ResponseInputContent::Text(SUMMARY_INSTRUCTION.to_string()),
            name: None,
        });
        let mut request = self.request_with(items);
        // A deterministic, tool-free, thinking-free pass: the instruction says
        // not to call tools, and no grammar or tool parser should run.
        request.tools = None;
        request.tool_choice = None;
        request.text = None;
        request.max_tool_calls = None;
        request.max_output_tokens = Some(max_tokens);
        request.sampling.max_tokens = Some(max_tokens);
        request.temperature = Some(0.0);
        request.sampling.temperature = Some(0.0);
        request.reasoning = Some(ResponseReasoningConfig {
            effort: Some("none".to_string()),
            summary: None,
        });
        self.translate(&request)
    }
}

impl CompactionBackend for ResponsesCompactionBackend<'_> {
    async fn count(&self, items: &[ResponseInputItem]) -> Result<usize, CompactionError> {
        let items = self.localized_items(items).await?;
        let chat = self.translate(&self.request_with(items))?;
        count_compaction_prompt(self.state, self.live, chat).await
    }

    async fn summarize(&self, head: &[ResponseInputItem]) -> Result<SummaryPass, CompactionError> {
        let fitting = self.fitting_summary.lock().unwrap().take();
        let (chat, prepared) = if let Some(fitting) = fitting {
            fitting
        } else {
            let (chat, mut prepared) = self.render_summary(head).await?;
            // A media prompt's length is known only after the worker expands
            // its media, so counting it here costs a second worker round trip.
            // When the scheduler runs the expanded-prompt check, that check
            // (installed on each attempt by `generate_prepared_summary`) is the
            // guard: it refuses an over-window prompt after expansion. Without
            // it (dedicated workers) the prompt is counted like a text one.
            if prepared.carries_media() && self.state.model_provider.can_check_expanded_prompt() {
                let context = self.state.effective_context_size();
                prepared.expanded_prompt_check = Some(
                    crate::server::model_provider::ExpandedPromptCheck::new(context, context),
                );
            } else {
                let fit = self.summary_fit(&mut prepared).await?;
                if !fit.fits() {
                    return Err(fit.overflow_error());
                }
            }
            (chat, prepared)
        };
        summarize_with_retry(self.summary_tokens, self.retry_budget(), |budget| {
            let mut chat = chat.clone();
            chat.params.max_tokens = Some(budget);
            generate_prepared_summary(self.state, self.live, chat, prepared.clone())
        })
        .await
    }

    async fn summary_fits(&self, head: &[ResponseInputItem]) -> Result<bool, CompactionError> {
        let (chat, mut prepared) = self.render_summary(head).await?;
        // The multi-pass search needs the number, so media is counted here.
        let fits = self.summary_fit(&mut prepared).await?.fits();
        if fits {
            *self.fitting_summary.lock().unwrap() = Some((chat, prepared));
        }
        Ok(fits)
    }
}

impl ResponsesCompactionBackend<'_> {
    /// Render the summary request for `head` under the largest summary budget.
    async fn render_summary(
        &self,
        head: &[ResponseInputItem],
    ) -> Result<
        (
            ChatCompletionRequest,
            crate::server::chat_request::PreparedChatRequest,
        ),
        CompactionError,
    > {
        let budget = self.retry_budget().unwrap_or(self.summary_tokens);
        let chat = self.summary_request(head, budget).await?;
        let prepared = render_chat_prompt(self.state, self.live, chat.clone())
            .await
            .map_err(CompactionError::Response)?;
        Ok((chat, prepared))
    }

    /// Count a rendered summary prompt against the window.
    async fn summary_fit(
        &self,
        prepared: &mut crate::server::chat_request::PreparedChatRequest,
    ) -> Result<SummaryFit, CompactionError> {
        let budget = self.retry_budget().unwrap_or(self.summary_tokens);
        let prompt_tokens =
            super::chat_compaction::count_prepared(self.state, self.live, prepared).await?;
        let max_tokens =
            resolve_server_max_tokens_with_live(&self.state.config, self.live, Some(budget));
        // The Responses summary budget is relative to the model window. The
        // worker checks how much KV the input actually needs at admission.
        Ok(SummaryFit {
            prompt_tokens,
            max_tokens,
            context: self.state.effective_context_size(),
        })
    }
}

/// Count the actual template and media expansion through the input-token path.
///
/// Used by: ResponsesCompactionBackend.
async fn count_compaction_prompt(
    state: &AppState,
    live: &std::sync::Arc<LiveSettings>,
    chat: ChatCompletionRequest,
) -> Result<usize, CompactionError> {
    let prepared = render_chat_prompt(state, live, chat)
        .await
        .map_err(CompactionError::Response)?;
    count_prompt_tokens(state, live, prepared)
        .await
        .map_err(|err| CompactionError::Response(err.into_error_response()))
}

/// Retry a cut-off handoff once and account for both generations.
///
/// Used by: ResponsesCompactionBackend, ChatCompactionBackend.
pub(super) async fn summarize_with_retry<F, Fut>(
    summary_tokens: usize,
    retry_tokens: Option<usize>,
    generate: F,
) -> Result<SummaryPass, CompactionError>
where
    F: Fn(usize) -> Fut,
    Fut: std::future::Future<Output = Result<SummaryGeneration, CompactionError>>,
{
    let first = generate(summary_tokens).await?;
    if !first.reached_budget {
        return Ok(first.pass);
    }
    let Some(retry_tokens) = retry_tokens else {
        return Err(CompactionError::SummaryFailed(format!(
            "the summary reached max_output_tokens ({}) before it finished; raise \
             max_output_tokens. Original context preserved.",
            first.max_tokens
        )));
    };
    tracing::info!(
        summary_tokens = first.max_tokens,
        retry_tokens,
        "Compaction summary reached its budget; retrying once"
    );
    let retry = generate(retry_tokens).await?;
    if retry.reached_budget {
        return Err(CompactionError::SummaryFailed(format!(
            "the compaction summary reached its {}-token budget, and its {}-token retry, \
             before it finished; original context preserved",
            first.max_tokens, retry.max_tokens
        )));
    }
    let mut pass = retry.pass;
    pass.prompt_tokens += first.pass.prompt_tokens;
    pass.completion_tokens += first.pass.completion_tokens;
    pass.cached_tokens += first.pass.cached_tokens;
    Ok(pass)
}

/// One summary generation and whether it stopped at its output budget.
pub(super) struct SummaryGeneration {
    pass: SummaryPass,
    /// Finished with `length`: the handoff is cut off and unusable.
    reached_budget: bool,
    /// The output budget the generation ran with.
    max_tokens: usize,
}

/// One non-streaming generation through the provider call
/// `non_stream_create_response` makes. It neither records a reasoning-echo
/// reply nor stores a response: the pass is not a turn of the conversation.
///
/// Used by: ResponsesCompactionBackend, ChatCompactionBackend.
pub(super) async fn generate_prepared_summary(
    state: &AppState,
    live: &std::sync::Arc<LiveSettings>,
    chat: ChatCompletionRequest,
    mut prepared: crate::server::chat_request::PreparedChatRequest,
) -> Result<SummaryGeneration, CompactionError> {
    if !state.can_accept_request() {
        return Err(CompactionError::Response(
            ErrorResponse::service_unavailable("All slots are busy. Please try again later."),
        ));
    }
    let max_tokens =
        resolve_server_max_tokens_with_live(&state.config, live, chat.params.max_tokens);
    let primed_open_thinking =
        is_prompt_primed_open_thinking(&state.thinking_markers, &prepared.prompt);
    let content_started = prepared.continues_content();
    let mut options = build_generate_options_with_live(&chat.params, &state.config, live, false);
    options.image_soft_tokens = prepared.image_soft_tokens;
    // A media prompt is bounded by the check after media expansion; a no-op
    // for callers that counted the prompt instead.
    crate::server::model_provider::AdmissionNotification::install_expanded_check(
        &mut options,
        prepared.expanded_prompt_check.take(),
    );
    // The model-side reasoning effort (#3435); `None` unless the model steers.
    options.model_reasoning_effort = prepared.model_reasoning_effort.clone();
    options.pre_rendered_prompt_tokens = prepared.prompt_token_ids.take();
    options.thinking_enter_block_on_start = primed_open_thinking;
    options.thinking_primed_close =
        super::chat::primed_open_thinking_close_marker(&state.thinking_markers, &prepared.prompt);
    // The summarized prefix is the prompt of earlier turns, so the prompt
    // cache can serve it.
    options.prompt_cache_ctx = build_prompt_cache_request_context(
        state,
        live,
        &chat,
        &prepared.image_data,
        &prepared.audio_data,
        prepared.boundary_renders(),
    );
    // Qwen4 controls for this request (#3796), decided by the rule the
    // streaming route uses, stop strings included (#4084).
    let think_controls = crate::server::qwen4_output_markers::stream_controls(
        crate::server::qwen4_output_markers::ThinkControls::for_state(state).as_ref(),
        options.stop_sequences.as_deref(),
    );
    let slot = state.slots.begin(
        &prepared.prompt,
        super::slots::slot_params_json(&options, false),
        Some(options.max_tokens as i64),
    );
    let provider = state.model_provider.clone();
    let live = live.clone();
    let cancellation = crate::server::model_provider::CancelOnDrop::default();
    let cancelled = cancellation.token();
    let result = tokio::task::spawn_blocking(move || {
        let result = provider.generate_with_media_and_videos_declared_live_cancellable(
            prepared.prompt,
            options,
            prepared.image_data,
            prepared.audio_data,
            prepared.videos,
            prepared.media,
            &live,
            cancelled,
            |stats| {
                slot.on_prefill_progress(stats.prompt_tokens, stats.cached_tokens, stats.processed);
            },
        )?;
        slot.finish(
            result.prompt_tokens,
            result.cached_tokens,
            result.completion_tokens,
            &result.text,
        );
        Ok(result)
    })
    .await
    .map_err(|err| {
        CompactionError::Response(ErrorResponse::internal_server_error(format!(
            "Compaction summary task failed: {err}"
        )))
    })?
    .map_err(|err| {
        let response = super::generation_error_to_response(err);
        if response.error.error_type == "exceed_context_size_error" {
            CompactionError::ContextLengthExceeded(response.error.message)
        } else {
            CompactionError::Response(response)
        }
    })?;
    state.metrics.record_request(
        result.prompt_tokens,
        result.completion_tokens,
        result.generation_time_ms,
    );
    let reached_budget = result.finish_reason == "length";
    // Qwen4 (#3796): a thinking marker the summary spells is text.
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
    let mut text = {
        let config = tool_calls::ReplyFilterConfig::new(None, primed_open_thinking)
            .with_answer_wrapper(tool_calls::answer_wrapper_enabled(&state.tokenizer))
            .with_content_started(content_started);
        let _scope = shaping.parse_scope();
        tool_calls::final_reply(&shaping.text, &config).content
    };
    shaping.unmask_in_place(&mut text);
    Ok(SummaryGeneration {
        pass: SummaryPass {
            text,
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.completion_tokens,
            cached_tokens: result.cached_tokens,
        },
        reached_budget,
        max_tokens,
    })
}

#[cfg(test)]
#[path = "responses_compact_route_tests.rs"]
mod responses_compact_route_tests;
