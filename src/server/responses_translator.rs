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

//! Bidirectional translator between the OpenAI Responses API and the
//! internal chat-completions request/response pipeline.
//!
//! ## Inbound
//!
//! [`responses_request_to_chat`] flattens a [`CreateResponseRequest`]
//! into the [`ChatCompletionRequest`] shape consumed by
//! [`crate::server::chat_request::prepare_chat_request_with_cache`]:
//!
//! 1. Resolve prior history. If `previous_response_id` is set, load the
//!    stored response and rehydrate its input + output as a transcript.
//!    Otherwise, if `conversation` is set, fetch the existing transcript.
//! 2. Render `instructions` (when present) as a leading system message.
//!    Per the OpenAI rule, instructions from a chained-from response are
//!    **not** carried — only the current request's instructions apply.
//! 3. Append the current request's inputs (string or item array).
//! 4. Convert tools/tool_choice/text.format into the chat-request fields.
//!
//! ## Outbound
//!
//! [`build_response_object`] takes the chat-completion generation result
//! plus any parsed tool calls and emits a [`ResponseObject`] with the
//! discriminated `output[]` array and the `output_text` aggregator.

use std::sync::Arc;

use crate::server::types::request::{
    ChatCompletionRequest, ContentPart, ImageUrl, Message, MessageContent, Role, Tool,
    ToolCallFunction, ToolCallInMessage,
};
use crate::server::types::responses_request::{
    CreateResponseRequest, INPUT_FILE_UNSUPPORTED, ResponseInputContent, ResponseInputItem,
    ResponseInputPart, ResponseInputRole, ResponseTool, ResponseToolOutput,
};
use crate::server::types::responses_response::{
    ConversationRefEchoed, ResponseErrorBody, ResponseFunctionCallOutput,
    ResponseIncompleteDetails, ResponseInputTokensDetails, ResponseItemStatus, ResponseObject,
    ResponseOutputContent, ResponseOutputItem, ResponseOutputMessage, ResponseOutputTokensDetails,
    ResponseReasoningOutput, ResponseReasoningPart, ResponseStatus, ResponseTextConfigEchoed,
    ResponseUsage, ToolChoiceEchoed,
};

use super::conversation_store::{ConversationItem, ConversationStore};
use super::responses_store::{ResponsesStore, StoredResponse};
use super::tool_calls::types::ToolCallParseResult;

/// Maximum unsupported-tool-types catch-all label seen in error messages.
/// `mcp` is not listed: it is a parsed tool type with its own refusal when
/// the MCP tool loop is off (issue #1457).
const UNSUPPORTED_TOOL_TYPES: &[&str] = &[
    "web_search",
    "file_search",
    "computer_use_preview",
    "code_interpreter",
    "image_generation",
    "custom",
    "apply_patch",
    "function_shell",
];

/// Translation errors surfaced as 400 by the route layer.
#[derive(Debug, thiserror::Error)]
pub enum ResponsesTranslateError {
    #[error("namespace '{0}' tools must be an array")]
    InvalidNamespace(String),
    #[error("Ambiguous tool name: {0}")]
    AmbiguousTool(String),
    #[error("previous_response_id and conversation are mutually exclusive")]
    PreviousAndConversation,
    #[error("previous_response_id '{0}' was not found or has expired")]
    PreviousNotFound(String),
    #[error(
        "conversation '{0}' was referenced but the conversation store is disabled on this server (--conversation-store-max-entries 0)"
    )]
    ConversationStoreDisabled(String),
    #[error("tool type '{0}' is not supported by mlxcel")]
    UnsupportedToolType(String),
    /// `previous_response_id` names a background response that is still
    /// `queued` or `in_progress`.
    #[error("previous response '{id}' has not finished (status: {status})")]
    PreviousNotFinished { id: String, status: &'static str },
    #[error("metadata is limited to 16 entries; received {0}")]
    MetadataTooLarge(usize),
    #[error("metadata keys are limited to 64 characters")]
    MetadataKeyTooLong,
    #[error("metadata values are limited to 512 characters")]
    MetadataValueTooLong,
    #[error("truncation='{0}' is not supported in Phase 1; only 'disabled' is accepted")]
    TruncationUnsupported(String),
    #[error("max_output_tokens must be > 0")]
    MaxOutputTokensInvalid,
    #[error("top_logprobs must be between 0 and 20")]
    TopLogprobsOutOfRange,
    #[error("{0}")]
    InvalidInputPart(String),
    #[error("invalid compaction item: {0}")]
    InvalidCompaction(String),
    /// An `mcp` tool or an `mcp_approval_response` item reached a server, or
    /// an endpoint, that does not run the MCP tool loop (issue #1457).
    #[error(
        "{0} needs the server-side MCP tool loop, which is disabled on this server or not served by this endpoint. It runs on POST /v1/responses when mlxcel-server starts with --mcp-tools and --mcp-servers-config <PATH> (or --mcp-servers-json <JSON>)"
    )]
    McpUnavailable(&'static str),
}

/// Inbound translation result. Carries the synthetic
/// [`ChatCompletionRequest`] plus the canonicalised input items the
/// route handler needs to persist for chain rehydration.
#[derive(Debug)]
pub struct TranslatedRequest {
    pub tool_names: ToolNames,
    pub chat_request: ChatCompletionRequest,
    pub canonical_input_items: Vec<ResponseInputItem>,
    pub effective_store: bool,
    pub conversation_id: Option<String>,
    /// The full rendered history as input items (chained history plus
    /// `input`, capsule expanded). Kept only for a request that carries
    /// `context_management`, which automatic compaction reads (issue #2397).
    pub resolved_items: Option<Vec<ResponseInputItem>>,
    /// Server labels whose `mcp_list_tools` item the chained history already
    /// holds, so the tool loop does not list them again (issue #1457).
    pub mcp_listed_servers: Vec<String>,
}

/// Flatten a Responses-API request into the chat-completions shape.
///
/// `responses_store` and `conversation_store` are consulted for
/// `previous_response_id` / `conversation` resolution. Either may be
/// `None` when the corresponding store is disabled; in that case the
/// caller is responsible for rejecting requests that reference those
/// stores before reaching this function.
pub fn responses_request_to_chat(
    request: &CreateResponseRequest,
    responses_store: Option<&Arc<ResponsesStore>>,
    conversation_store: Option<&Arc<ConversationStore>>,
) -> Result<TranslatedRequest, ResponsesTranslateError> {
    responses_request_to_chat_with_mcp(request, responses_store, conversation_store, false)
}

/// [`responses_request_to_chat`] for a caller that may run the server-side
/// MCP tool loop (issue #1457). With `mcp_enabled` an `mcp` tool declaration
/// and an `mcp_approval_response` item are accepted; the MCP tools themselves
/// are added to the chat request by the route, which knows the servers.
/// Without it both are refused with a message naming the opt-in.
///
/// Used by: `POST /v1/responses`.
pub fn responses_request_to_chat_with_mcp(
    request: &CreateResponseRequest,
    responses_store: Option<&Arc<ResponsesStore>>,
    conversation_store: Option<&Arc<ConversationStore>>,
    mcp_enabled: bool,
) -> Result<TranslatedRequest, ResponsesTranslateError> {
    if request.previous_response_id.is_some() && request.conversation.is_some() {
        return Err(ResponsesTranslateError::PreviousAndConversation);
    }
    if let Some(meta) = request.metadata.as_ref()
        && meta.len() > 16
    {
        return Err(ResponsesTranslateError::MetadataTooLarge(meta.len()));
    }
    if let Some(meta) = request.metadata.as_ref() {
        for (key, value) in meta {
            if key.chars().count() > 64 {
                return Err(ResponsesTranslateError::MetadataKeyTooLong);
            }
            if value.chars().count() > 512 {
                return Err(ResponsesTranslateError::MetadataValueTooLong);
            }
        }
    }
    if let Some(trunc) = request.truncation.as_deref()
        && !trunc.is_empty()
        && trunc != "disabled"
    {
        return Err(ResponsesTranslateError::TruncationUnsupported(
            trunc.to_string(),
        ));
    }
    if let Some(cap) = request.max_output_tokens
        && cap == 0
    {
        return Err(ResponsesTranslateError::MaxOutputTokensInvalid);
    }
    if let Some(top) = request.top_logprobs
        && top > 20
    {
        return Err(ResponsesTranslateError::TopLogprobsOutOfRange);
    }
    reject_unsupported_tools(request.tools.as_deref(), mcp_enabled)?;
    // Refused before the chained response is looked up, so the caller reads
    // why the item is not served rather than a lookup failure.
    if !mcp_enabled
        && let crate::server::types::responses_request::ResponseInput::Items(items) = &request.input
        && items
            .iter()
            .any(|item| matches!(item, ResponseInputItem::McpApprovalResponse { .. }))
    {
        return Err(ResponsesTranslateError::McpUnavailable(
            "input item type 'mcp_approval_response'",
        ));
    }

    // Resolve prior items (history) from the chained reference.
    let mut prior_items: Vec<ResponseInputItem> = Vec::new();
    if let Some(prev_id) = request.previous_response_id.as_deref() {
        let store = responses_store
            .ok_or_else(|| ResponsesTranslateError::PreviousNotFound(prev_id.to_string()))?;
        // An active background job has no output to chain from yet. Checked
        // before the lookup: a job that finishes in between is then found.
        if let Some(status) = store.background_status(prev_id) {
            return Err(ResponsesTranslateError::PreviousNotFinished {
                id: prev_id.to_string(),
                status: status.as_str(),
            });
        }
        let stored = store
            .get(prev_id)
            .ok_or_else(|| ResponsesTranslateError::PreviousNotFound(prev_id.to_string()))?;
        prior_items.extend(stored.input_items.clone());
        prior_items.extend(stored_outputs_as_input_items(&stored));
    } else if let Some(conv_ref) = request.conversation.as_ref() {
        // Reject when the conversation store is disabled — silently
        // ignoring the reference would leave the client thinking they
        // had multi-turn context when they don't (review H3).
        let store = conversation_store.ok_or_else(|| {
            ResponsesTranslateError::ConversationStoreDisabled(conv_ref.id().to_string())
        })?;
        if let Some(transcript) = store.get(conv_ref.id()) {
            for item in transcript.items {
                match item {
                    ConversationItem::Input(input) => prior_items.push(input),
                    ConversationItem::Output(output) => {
                        prior_items.extend(output_to_input_items(&output));
                    }
                }
            }
        }
    }

    // Append the current request's input items.
    let current_items = request.input.clone().into_items();
    let mcp_listed_servers =
        crate::server::responses_mcp_lowering::listed_mcp_servers(&prior_items);
    let mut canonical_input_items = current_items.clone();
    let mut all_items = prior_items;
    all_items.extend(current_items);
    if let Some(compacted) =
        crate::server::responses_compaction::canonical_compaction_input(&all_items)
    {
        canonical_input_items = compacted;
    }
    // Expand the newest compaction capsule (issue #2397). It runs on the
    // concatenated history because a chained request carries its capsule in
    // the stored input, not in the current one.
    let all_items = crate::server::responses_compaction::resolve_compaction(all_items)
        .map_err(ResponsesTranslateError::InvalidCompaction)?;

    // Build the chat-completion messages. Instructions go in as a
    // leading system message so the existing template renderer treats
    // them like any other system turn.
    let mut messages: Vec<Message> = Vec::with_capacity(all_items.len() + 1);
    if let Some(ref instr) = request.instructions
        && !instr.is_empty()
    {
        messages.push(Message {
            role: Role::System,
            content: MessageContent::Text(instr.clone()),
            name: None,
            tool_call_id: None,
            reasoning: None,
            tool_calls: None,
        });
    }
    messages.extend(
        input_items_to_messages(&all_items).map_err(ResponsesTranslateError::InvalidInputPart)?,
    );

    let (tools, tool_names) = function_tools(request.tools.as_deref())?;
    let tool_choice = request.tool_choice.clone();
    let response_format = request
        .text
        .as_ref()
        .and_then(|t| t.format.as_ref())
        .and_then(|f| f.to_response_format_value());

    let mut sampling = request.sampling.clone();
    if sampling.max_tokens.is_none() {
        sampling.max_tokens = request.max_output_tokens;
    }
    if sampling.temperature.is_none() {
        sampling.temperature = request.temperature;
    }
    if sampling.top_p.is_none() {
        sampling.top_p = request.top_p;
    }

    let stream_options = if request.stream {
        Some(crate::server::types::request::StreamOptions {
            include_usage: true,
        })
    } else {
        None
    };

    let user = request
        .user
        .clone()
        .or_else(|| request.safety_identifier.clone());

    let chat_request = ChatCompletionRequest {
        model: request.model.clone(),
        messages,
        stream: request.stream,
        stream_options,
        logprobs: None,
        top_logprobs: request.top_logprobs,
        tools,
        tool_choice,
        parallel_tool_calls: request.parallel_tool_calls,
        chat_template_kwargs: None,
        // Only a nested `extra_body.cache_salt` is carried, so the chat
        // request resolves and validates it under the Chat rule (#4106).
        extra_body: crate::server::prompt_cache::cache_salt::nested_extra_body(&request.extra),
        prompt_cache_key: request.prompt_cache_key.clone(),
        cache_prompt: None,
        // The tenant salt (#4106) must survive translation, or the request
        // would land in the shared unsalted pool.
        cache_salt: request.cache_salt.clone(),
        user,
        reasoning_effort: request.reasoning.as_ref().and_then(|r| r.effort.clone()),
        // Carried so the shared image-geometry refusal sees them (#3265).
        extra_body_fields: crate::server::types::request::image_geometry_fields(&request.extra),
        response_format,
        params: sampling,
    };

    let effective_store = request.store.unwrap_or(true);
    let conversation_id = request.conversation.as_ref().map(|c| c.id().to_string());
    let resolved_items = request.context_management.is_some().then_some(all_items);

    Ok(TranslatedRequest {
        tool_names,
        chat_request,
        canonical_input_items,
        effective_store,
        conversation_id,
        resolved_items,
        mcp_listed_servers,
    })
}

fn reject_unsupported_tools(
    tools: Option<&[ResponseTool]>,
    mcp_enabled: bool,
) -> Result<(), ResponsesTranslateError> {
    let Some(tools) = tools else {
        return Ok(());
    };
    for tool in tools {
        if !mcp_enabled && matches!(tool, ResponseTool::Mcp(_)) {
            return Err(ResponsesTranslateError::McpUnavailable("tool type 'mcp'"));
        }
        if let ResponseTool::Unsupported = tool {
            // Pick the most informative label we know about; the
            // deserialiser stripped the type tag so we surface the
            // canonical list in the error message.
            return Err(ResponsesTranslateError::UnsupportedToolType(format!(
                "<unsupported> (one of: {})",
                UNSUPPORTED_TOOL_TYPES.join(", ")
            )));
        }
    }
    Ok(())
}

/// Do not split on "__": it is legal in both names and namespaces.
#[derive(Debug, Clone, Default)]
pub struct ToolNames(std::collections::HashMap<String, (Option<String>, String)>);

impl ToolNames {
    pub(crate) fn resolve(&self, name: &str) -> (Option<String>, String) {
        self.0
            .get(name)
            .cloned()
            .unwrap_or_else(|| (None, name.to_owned()))
    }
}

fn chat_name(namespace: Option<&str>, name: &str) -> String {
    namespace.map_or_else(|| name.to_owned(), |ns| format!("{ns}__{name}"))
}

pub(crate) fn function_tools(
    tools: Option<&[ResponseTool]>,
) -> Result<(Option<Vec<Tool>>, ToolNames), ResponsesTranslateError> {
    use crate::server::types::request::FunctionDefinition;
    let mut out = Vec::new();
    let mut names = ToolNames::default();
    let mut add = |namespace: Option<&str>, mut function: FunctionDefinition| {
        let flat = chat_name(namespace, &function.name);
        let origin = (
            namespace.map(str::to_owned),
            std::mem::replace(&mut function.name, flat.clone()),
        );
        if let Some(previous) = names.0.get(&flat)
            && previous != &origin
        {
            return Err(ResponsesTranslateError::AmbiguousTool(flat));
        }
        names.0.insert(flat, origin);
        out.push(Tool {
            tool_type: "function".to_owned(),
            function,
        });
        Ok(())
    };
    for tool in tools.unwrap_or_default() {
        match tool {
            ResponseTool::Function(f) => add(None, f.to_function_definition())?,
            ResponseTool::Namespace(ns) => {
                let inner = ns
                    .tools
                    .as_array()
                    .ok_or_else(|| ResponsesTranslateError::InvalidNamespace(ns.name.clone()))?;
                for entry in inner {
                    if entry["type"] != "function" {
                        continue;
                    }
                    let Some(name) = entry["name"].as_str().filter(|n| !n.is_empty()) else {
                        continue;
                    };
                    add(
                        Some(&ns.name),
                        FunctionDefinition {
                            name: name.to_owned(),
                            description: entry["description"].as_str().map(str::to_owned),
                            parameters: entry.get("parameters").filter(|v| !v.is_null()).cloned(),
                        },
                    )?;
                }
            }
            ResponseTool::Mcp(_) | ResponseTool::Unsupported => {}
        }
    }
    Ok(((!out.is_empty()).then_some(out), names))
}

const IMAGE_OUTPUT_FOLLOWUP: &str = "[Image output attached in the next message]";

fn lower_parts(
    parts: &[ResponseInputPart],
    collect_images: bool,
) -> Result<(Vec<ContentPart>, Vec<ImageUrl>), String> {
    let mut lowered = Vec::with_capacity(parts.len());
    let mut images = Vec::new();
    for part in parts {
        let content_part = ContentPart::try_from(part)?;
        if collect_images && let ContentPart::ImageUrl { image_url } = &content_part {
            images.push(image_url.clone());
        }
        lowered.push(content_part);
    }
    Ok((lowered, images))
}

fn lower_tool_output_parts(parts: &[ResponseInputPart]) -> Result<(String, Vec<ImageUrl>), String> {
    let mut lines = Vec::new();
    let mut images = Vec::new();
    let mut leftovers = Vec::new();

    for part in parts {
        match part {
            ResponseInputPart::InputText { text }
            | ResponseInputPart::Text { text }
            | ResponseInputPart::OutputText { text } => {
                lines.push(text.clone());
            }
            ResponseInputPart::Refusal { refusal } => lines.push(refusal.clone()),
            ResponseInputPart::InputImage { .. } => {
                let lowered = ContentPart::try_from(part)?;
                let ContentPart::ImageUrl { image_url } = lowered else {
                    return Err("input_image did not lower to an image part".to_string());
                };
                images.push(image_url);
            }
            ResponseInputPart::ImageUrl { image_url } => images.push(image_url.clone()),
            ResponseInputPart::InputFile { .. } => {
                return Err(INPUT_FILE_UNSUPPORTED.to_string());
            }
            ResponseInputPart::VideoUrl { .. }
            | ResponseInputPart::InputAudio { .. }
            | ResponseInputPart::Unknown { .. } => leftovers.push(part.to_json_value()),
        }
    }

    if !leftovers.is_empty() {
        lines.push(
            serde_json::to_string(&leftovers)
                .map_err(|err| format!("failed to serialize function_call_output parts: {err}"))?,
        );
    }
    if !images.is_empty() {
        lines.push(IMAGE_OUTPUT_FOLLOWUP.to_string());
    }

    Ok((lines.join("\n"), images))
}

fn image_followup_message(images: Vec<ImageUrl>) -> Message {
    Message {
        role: Role::User,
        content: MessageContent::Parts(
            images
                .into_iter()
                .map(|image_url| ContentPart::ImageUrl { image_url })
                .collect(),
        ),
        name: None,
        tool_call_id: None,
        reasoning: None,
        tool_calls: None,
    }
}

/// Convert a flat list of input items into chat-completion messages.
///
/// `function_call` items become assistant messages with `tool_calls`;
/// `function_call_output` items become tool messages with the matching
/// `tool_call_id`. A `reasoning` item is not emitted as its own turn; instead
/// its text is buffered and attached to the parallel `reasoning` field of the
/// following assistant turn (issue #362) so templates that read
/// `message.get('reasoning')` see prior thinking. A reasoning item that is not
/// followed by an assistant turn before the next turn boundary is dropped.
fn input_items_to_messages(items: &[ResponseInputItem]) -> Result<Vec<Message>, String> {
    // MCP history renders as function calls and their outputs (issue #1457).
    let lowered;
    let items = if crate::server::responses_mcp_lowering::has_mcp_items(items) {
        lowered = crate::server::responses_mcp_lowering::lower_mcp_items(items.to_vec());
        lowered.as_slice()
    } else {
        items
    };
    let mut out: Vec<Message> = Vec::new();
    let mut pending_tool_calls: Vec<ToolCallInMessage> = Vec::new();
    let mut pending_reasoning: Option<String> = None;

    for item in items {
        match item {
            ResponseInputItem::Message {
                role,
                content,
                name,
            } => {
                let converted_role = convert_role(*role);
                // Flush any pending tool calls as an assistant turn
                // before emitting the next role message.
                if !pending_tool_calls.is_empty() {
                    out.push(Message {
                        role: Role::Assistant,
                        content: MessageContent::Text(String::new()),
                        name: None,
                        tool_call_id: None,
                        reasoning: pending_reasoning.take(),
                        tool_calls: Some(std::mem::take(&mut pending_tool_calls)),
                    });
                }
                let reasoning = if converted_role == Role::Assistant {
                    pending_reasoning.take()
                } else {
                    None
                };
                let (message_content, followup_images) = match content {
                    ResponseInputContent::Text(text) => {
                        (MessageContent::Text(text.clone()), Vec::new())
                    }
                    ResponseInputContent::Parts(parts) => {
                        if converted_role != Role::Assistant
                            && let Some(part_type) = parts
                                .iter()
                                .find_map(ResponseInputPart::assistant_only_type)
                        {
                            return Err(format!(
                                "input part type '{part_type}' is not supported by this server"
                            ));
                        }
                        let (lowered, images) = lower_parts(parts, converted_role != Role::User)?;
                        if converted_role == Role::User {
                            (MessageContent::Parts(lowered), Vec::new())
                        } else {
                            let retained = lowered
                                .into_iter()
                                .filter(|part| !matches!(part, ContentPart::ImageUrl { .. }))
                                .collect::<Vec<_>>();
                            let content = if retained
                                .iter()
                                .all(|part| matches!(part, ContentPart::Text { .. }))
                            {
                                MessageContent::Text(
                                    retained
                                        .iter()
                                        .filter_map(|part| match part {
                                            ContentPart::Text { text } => Some(text.as_str()),
                                            _ => None,
                                        })
                                        .collect::<Vec<_>>()
                                        .join(""),
                                )
                            } else {
                                MessageContent::Parts(retained)
                            };
                            (content, images)
                        }
                    }
                };
                out.push(Message {
                    role: converted_role,
                    content: message_content,
                    name: name.clone(),
                    tool_call_id: None,
                    reasoning,
                    tool_calls: None,
                });
                if !followup_images.is_empty() {
                    out.push(image_followup_message(followup_images));
                }
                // A turn boundary consumes any leftover reasoning so it cannot
                // leak onto a later, unrelated assistant turn.
                pending_reasoning = None;
            }
            ResponseInputItem::FunctionCall {
                namespace,
                call_id,
                name,
                arguments,
            } => {
                pending_tool_calls.push(ToolCallInMessage {
                    id: call_id.clone(),
                    call_type: "function".to_string(),
                    function: ToolCallFunction {
                        name: chat_name(namespace.as_deref(), name),
                        arguments: arguments.clone(),
                    },
                });
            }
            ResponseInputItem::FunctionCallOutput { call_id, output } => {
                if !pending_tool_calls.is_empty() {
                    out.push(Message {
                        role: Role::Assistant,
                        content: MessageContent::Text(String::new()),
                        name: None,
                        tool_call_id: None,
                        reasoning: pending_reasoning.take(),
                        tool_calls: Some(std::mem::take(&mut pending_tool_calls)),
                    });
                }
                let (tool_content, images) = match output {
                    ResponseToolOutput::Text(text) => (text.clone(), Vec::new()),
                    ResponseToolOutput::Parts(parts) => lower_tool_output_parts(parts)?,
                };
                out.push(Message {
                    role: Role::Tool,
                    content: MessageContent::Text(tool_content),
                    name: None,
                    tool_call_id: Some(call_id.clone()),
                    reasoning: None,
                    tool_calls: None,
                });
                if !images.is_empty() {
                    out.push(image_followup_message(images));
                }
                // A tool-output turn is not an assistant turn, so any buffered
                // reasoning that was not consumed by the flush above (e.g.
                // malformed input: Reasoning immediately followed by
                // FunctionCallOutput with no preceding FunctionCall) must be
                // cleared here. Without this, the buffered reasoning leaks onto
                // the next assistant turn, violating the invariant that a
                // reasoning item not followed by an assistant turn before the
                // next turn boundary is dropped.
                pending_reasoning = None;
            }
            ResponseInputItem::Compaction { .. } => {
                // `responses_request_to_chat` expands every capsule before
                // lowering; one reaching here would silently lose context.
                return Err("compaction item was not expanded before rendering".to_string());
            }
            ResponseInputItem::McpListTools { .. }
            | ResponseInputItem::McpCall { .. }
            | ResponseInputItem::McpApprovalRequest { .. }
            | ResponseInputItem::McpApprovalResponse { .. } => {
                return Err("MCP item was not lowered before rendering".to_string());
            }
            ResponseInputItem::CompactionTrigger => {
                // A trigger is answered before rendering: the route strips it
                // and runs the compaction path instead of a generation.
                return Err("compaction_trigger was not stripped before rendering".to_string());
            }
            ResponseInputItem::Reasoning { content } => {
                // Buffer the reasoning text and attach it to the following
                // assistant turn (issue #362) so templates that render
                // `message.get('reasoning')` see the model's prior thinking.
                let text = content
                    .iter()
                    .map(|p| p.text.as_str())
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    pending_reasoning = Some(text);
                }
            }
        }
    }

    if !pending_tool_calls.is_empty() {
        out.push(Message {
            role: Role::Assistant,
            content: MessageContent::Text(String::new()),
            name: None,
            tool_call_id: None,
            reasoning: pending_reasoning.take(),
            tool_calls: Some(pending_tool_calls),
        });
    }

    Ok(out)
}

fn convert_role(role: ResponseInputRole) -> Role {
    match role {
        ResponseInputRole::User => Role::User,
        // `developer` is a refinement on `system` from the OpenAI API;
        // mlxcel treats both as system turns.
        ResponseInputRole::Assistant => Role::Assistant,
        ResponseInputRole::System | ResponseInputRole::Developer => Role::System,
    }
}

/// Render a stored response's outputs as input items so they can be
/// replayed as conversation history on a chained call.
fn stored_outputs_as_input_items(stored: &StoredResponse) -> Vec<ResponseInputItem> {
    let mut out: Vec<ResponseInputItem> = Vec::new();
    for item in &stored.response.output {
        out.extend(output_to_input_items(item));
    }
    out
}

fn output_to_input_items(output: &ResponseOutputItem) -> Vec<ResponseInputItem> {
    match output {
        ResponseOutputItem::Message(msg) => {
            let role = if msg.role == "assistant" {
                ResponseInputRole::Assistant
            } else {
                ResponseInputRole::User
            };
            let text: String = msg
                .content
                .iter()
                .map(|c| match c {
                    ResponseOutputContent::OutputText { text, .. } => text.as_str(),
                    ResponseOutputContent::Refusal { refusal } => refusal.as_str(),
                })
                .collect::<Vec<_>>()
                .join("");
            vec![ResponseInputItem::Message {
                role,
                content: ResponseInputContent::Text(text),
                name: None,
            }]
        }
        // An incomplete call is visible in the response, but was never issued.
        ResponseOutputItem::FunctionCall(f) if f.status == ResponseItemStatus::Incomplete => vec![],
        ResponseOutputItem::FunctionCall(f) => vec![ResponseInputItem::FunctionCall {
            namespace: f.namespace.clone(),
            call_id: f.call_id.clone(),
            name: f.name.clone(),
            arguments: f.arguments.clone(),
        }],
        // Reasoning output items are not replayed — the model can
        // regenerate reasoning when prompted again.
        ResponseOutputItem::Reasoning(_) => vec![],
        // A capsule replays as the input item it was minted from, so a
        // chained request expands it like a client-sent one.
        ResponseOutputItem::Compaction(c) => vec![ResponseInputItem::Compaction {
            encrypted_content: c.encrypted_content.clone(),
        }],
        // MCP items replay as themselves; the lowering pass renders them as
        // function calls and outputs (issue #1457).
        ResponseOutputItem::McpListTools(list) => vec![ResponseInputItem::McpListTools {
            server_label: list.server_label.clone(),
        }],
        ResponseOutputItem::McpCall(call) => vec![ResponseInputItem::McpCall {
            id: call.id.clone(),
            server_label: call.server_label.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            output: call.output.clone(),
            error: call.error.clone(),
            approval_request_id: call.approval_request_id.clone(),
        }],
        ResponseOutputItem::McpApprovalRequest(request) => {
            vec![ResponseInputItem::McpApprovalRequest {
                id: request.id.clone(),
                server_label: request.server_label.clone(),
                name: request.name.clone(),
                arguments: request.arguments.clone(),
            }]
        }
    }
}

/// Outbound assembly state.
///
/// Built once per request and passed into [`build_response_object`] to
/// avoid threading dozens of fields through the call site.
pub struct OutboundContext<'a> {
    pub tool_names: Option<&'a ToolNames>,
    pub timings: Option<super::types::native_completion::NativeTimings>,
    pub response_id: String,
    pub model_id: String,
    pub created_at: f64,
    pub completed_at: f64,
    pub status: ResponseStatus,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: usize,
    pub text: String,
    pub reasoning_text: Option<String>,
    pub parsed_tool_calls: Option<&'a ToolCallParseResult>,
    pub max_tool_calls: Option<usize>,
    pub request: &'a CreateResponseRequest,
    pub error: Option<ResponseErrorBody>,
    pub incomplete_reason: Option<String>,
    pub finish_reason: String,
}

/// Build the full [`ResponseObject`] from the generation outcome and
/// the original request (used for echoing fields back to the client).
pub fn build_response_object(ctx: OutboundContext<'_>) -> ResponseObject {
    let mut output: Vec<ResponseOutputItem> = Vec::new();
    let mut output_text_acc = String::new();

    // Reasoning item first (matches OpenAI ordering — reasoning before
    // the final message when both are emitted).
    if let Some(reasoning) = ctx.reasoning_text.as_ref().filter(|s| !s.is_empty()) {
        output.push(ResponseOutputItem::Reasoning(ResponseReasoningOutput {
            id: format!("rs_{}", short_uuid()),
            status: ResponseItemStatus::Completed,
            content: vec![ResponseReasoningPart::ReasoningText {
                text: reasoning.clone(),
            }],
        }));
    }

    // Function-call items.
    let mut emitted_tool_calls = 0usize;
    if let Some(parsed) = ctx.parsed_tool_calls {
        for call in &parsed.tool_calls {
            if let Some(max) = ctx.max_tool_calls
                && emitted_tool_calls >= max
            {
                break;
            }
            let (namespace, name) = ctx.tool_names.map_or_else(
                || (None, call.name.clone()),
                |names| names.resolve(&call.name),
            );
            output.push(ResponseOutputItem::FunctionCall(
                ResponseFunctionCallOutput {
                    id: format!("fc_{}", short_uuid()),
                    call_id: call
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", short_uuid())),
                    namespace,
                    name,
                    arguments: call.arguments.clone(),
                    status: ResponseItemStatus::Completed,
                },
            ));
            emitted_tool_calls += 1;
        }
    }

    // Message item (only when there is text to emit; tool-only turns
    // omit the message item per the OpenAI shape).
    let has_text_content = !ctx.text.is_empty();
    let emitted_tools = emitted_tool_calls > 0;
    if has_text_content || !emitted_tools {
        let content = ResponseOutputContent::output_text(ctx.text.clone());
        output_text_acc.push_str(&ctx.text);
        output.push(ResponseOutputItem::Message(
            ResponseOutputMessage::new_assistant(format!("msg_{}", short_uuid()), vec![content]),
        ));
    }

    let usage = ResponseUsage {
        input_tokens: ctx.prompt_tokens,
        output_tokens: ctx.completion_tokens,
        total_tokens: ctx.prompt_tokens + ctx.completion_tokens,
        input_tokens_details: Some(ResponseInputTokensDetails {
            cached_tokens: ctx.cached_tokens,
        }),
        output_tokens_details: Some(ResponseOutputTokensDetails {
            reasoning_tokens: ctx.reasoning_tokens,
        }),
        mcp: None,
    };

    let metadata = ctx.request.metadata.clone();
    let tools_echo = ctx.request.tools.as_ref().map(|tools| echo_tools(tools));
    let tool_choice_echo = ctx
        .request
        .tool_choice
        .as_ref()
        .map(ToolChoiceEchoed::from_choice);
    let text_echo = ctx
        .request
        .text
        .as_ref()
        .map(ResponseTextConfigEchoed::from_config);
    let conversation_echo = ctx
        .request
        .conversation
        .as_ref()
        .map(|c| ConversationRefEchoed::Id(c.id().to_string()));
    let incomplete_details = ctx
        .incomplete_reason
        .map(|r| ResponseIncompleteDetails { reason: r });

    ResponseObject {
        id: ctx.response_id,
        object: "response".to_string(),
        created_at: ctx.created_at,
        completed_at: Some(ctx.completed_at),
        status: ctx.status,
        model: ctx.model_id,
        output,
        output_text: output_text_acc,
        usage,
        timings: ctx.timings,
        error: ctx.error,
        incomplete_details,
        instructions: ctx.request.instructions.clone(),
        tools: tools_echo,
        tool_choice: tool_choice_echo,
        text: text_echo,
        reasoning: ctx.request.reasoning.clone(),
        metadata,
        temperature: ctx.request.temperature,
        top_p: ctx.request.top_p,
        parallel_tool_calls: ctx.request.parallel_tool_calls,
        truncation: ctx.request.truncation.clone(),
        max_output_tokens: ctx.request.max_output_tokens,
        max_tool_calls: ctx.request.max_tool_calls,
        top_logprobs: ctx.request.top_logprobs,
        previous_response_id: ctx.request.previous_response_id.clone(),
        conversation: conversation_echo,
        prompt_cache_key: ctx.request.prompt_cache_key.clone(),
        service_tier: ctx.request.service_tier.clone(),
        user: ctx
            .request
            .user
            .clone()
            .or_else(|| ctx.request.safety_identifier.clone()),
        store: ctx.request.store,
        background: ctx.request.background.filter(|background| *background),
    }
}

fn echo_tools(tools: &[ResponseTool]) -> Vec<serde_json::Value> {
    tools
        .iter()
        .filter_map(|t| match t {
            ResponseTool::Function(f) => Some(serde_json::json!({
                "type": "function",
                "name": f.name,
                "description": f.description,
                "parameters": f.parameters,
                "strict": f.strict,
            })),
            ResponseTool::Namespace(ns) => {
                let mut echo = ns.extra.clone();
                echo.insert("type".into(), serde_json::json!("namespace"));
                echo.insert("name".into(), serde_json::json!(ns.name));
                echo.insert("tools".into(), ns.tools.clone());
                Some(serde_json::Value::Object(echo))
            }
            ResponseTool::Mcp(mcp) => Some(mcp.echo()),
            ResponseTool::Unsupported => None,
        })
        .collect()
}

pub(crate) fn short_uuid() -> String {
    let raw = uuid::Uuid::new_v4().simple().to_string();
    raw.chars().take(16).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::server::chat_request::{prepare_chat_request_with_cache, resolve_effective_kwargs};
    use crate::server::chat_template::{ChatTemplateProcessor, template_rejection_message};
    use crate::server::types::request::SamplingParams;
    use crate::server::types::responses_request::{
        ConversationRef, ResponseInput, ResponseReasoningConfig, ResponseTextConfig,
        ResponseTextFormat,
    };

    #[test]
    fn truncated_inkling_call_is_not_replayed_as_history() {
        let mut call = ResponseFunctionCallOutput {
            namespace: None,
            id: "fc_1".into(),
            call_id: "call_1".into(),
            name: "weather".into(),
            arguments: "{}".into(),
            status: ResponseItemStatus::Incomplete,
        };
        assert!(output_to_input_items(&ResponseOutputItem::FunctionCall(call.clone())).is_empty());
        call.status = ResponseItemStatus::Completed;
        assert!(matches!(
            output_to_input_items(&ResponseOutputItem::FunctionCall(call)).as_slice(),
            [ResponseInputItem::FunctionCall { call_id, .. }] if call_id == "call_1"
        ));
    }

    fn make_request(input: ResponseInput) -> CreateResponseRequest {
        CreateResponseRequest {
            model: "m".to_string(),
            input,
            instructions: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            text: None,
            reasoning: None,
            conversation: None,
            previous_response_id: None,
            store: None,
            stream: false,
            stream_options: None,
            max_output_tokens: None,
            max_tool_calls: None,
            truncation: None,
            temperature: None,
            top_p: None,
            top_logprobs: None,
            metadata: None,
            prompt_cache_key: None,
            cache_salt: None,
            user: None,
            safety_identifier: None,
            background: None,
            service_tier: None,
            context_management: None,
            sampling: SamplingParams::default(),
            extra: serde_json::Map::new(),
        }
    }

    #[test]
    fn rejects_previous_id_with_conversation() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.previous_response_id = Some("resp_x".to_string());
        req.conversation = Some(ConversationRef::Id("conv_y".to_string()));
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::PreviousAndConversation
        ));
    }

    #[test]
    fn background_true_translates_like_a_foreground_request() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.background = Some(true);
        let translated = responses_request_to_chat(&req, None, None).expect("translates");
        assert_eq!(translated.chat_request.messages.len(), 1);
    }

    #[test]
    fn rejects_truncation_auto() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.truncation = Some("auto".to_string());
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::TruncationUnsupported(_)
        ));
    }

    #[test]
    fn rejects_metadata_over_16() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        let mut m = HashMap::new();
        for i in 0..17 {
            m.insert(format!("k{i}"), "v".to_string());
        }
        req.metadata = Some(m);
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(err, ResponsesTranslateError::MetadataTooLarge(17)));
    }

    #[test]
    fn metadata_key_over_64_chars_is_rejected() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.metadata = Some(HashMap::from([("k".repeat(65), "v".to_string())]));
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(err, ResponsesTranslateError::MetadataKeyTooLong));

        req.metadata = Some(HashMap::from([("k".repeat(64), "v".to_string())]));
        assert!(responses_request_to_chat(&req, None, None).is_ok());
    }

    #[test]
    fn metadata_value_over_512_chars_is_rejected() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.metadata = Some(HashMap::from([("k".to_string(), "v".repeat(513))]));
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(err, ResponsesTranslateError::MetadataValueTooLong));

        req.metadata = Some(HashMap::from([("k".to_string(), "v".repeat(512))]));
        assert!(responses_request_to_chat(&req, None, None).is_ok());
    }

    #[test]
    fn rejects_unsupported_tool_type() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.tools = Some(vec![ResponseTool::Unsupported]);
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::UnsupportedToolType(_)
        ));
    }

    #[test]
    fn maps_string_input_to_single_user_message() {
        let req = make_request(ResponseInput::Text("hello".to_string()));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert_eq!(translated.chat_request.messages.len(), 1);
        assert!(matches!(
            translated.chat_request.messages[0].role,
            Role::User
        ));
        assert_eq!(translated.chat_request.messages[0].content.text(), "hello");
    }

    #[test]
    fn responses_reasoning_effort_reaches_chat_request() {
        let mut req = make_request(ResponseInput::Text("think".to_string()));
        req.reasoning = Some(ResponseReasoningConfig {
            effort: Some("high".to_string()),
            summary: Some("auto".to_string()),
        });

        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert_eq!(
            translated.chat_request.reasoning_effort.as_deref(),
            Some("high")
        );
    }

    #[tokio::test]
    async fn responses_reasoning_effort_template_rejection_survives_translation() {
        let mut req = make_request(ResponseInput::Text("think".to_string()));
        req.reasoning = Some(ResponseReasoningConfig {
            effort: Some("high".to_string()),
            summary: None,
        });

        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let processor = ChatTemplateProcessor::with_template(
            "{% if reasoning_effort not in ['low', 'medium'] %}{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}{% endif %}ok"
                .to_string(),
        );
        let err = match prepare_chat_request_with_cache(
            &processor,
            &translated.chat_request,
            None,
            false,
            false,
            true,
            &crate::tokenizer::ThinkingMarkers::default(),
        )
        .await
        {
            Ok(_) => panic!("unsupported Responses effort must remain a template rejection"),
            Err(err) => err,
        };

        assert_eq!(
            template_rejection_message(&err),
            Some("Unexpected reasoning effort high")
        );
    }

    #[tokio::test]
    async fn responses_template_engine_failure_still_uses_prompt_fallback() {
        let req = make_request(ResponseInput::Text("plain fallback".to_string()));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let processor = ChatTemplateProcessor::with_template("{% if %}".to_string());

        let prepared = prepare_chat_request_with_cache(
            &processor,
            &translated.chat_request,
            None,
            false,
            false,
            true,
            &crate::tokenizer::ThinkingMarkers::default(),
        )
        .await
        .expect("engine-side render failure should keep fallback behavior");

        assert_eq!(prepared.prompt, "User: plain fallback\n\nAssistant: ");
    }

    #[test]
    fn responses_reasoning_effort_none_disables_thinking() {
        let mut req = make_request(ResponseInput::Text("answer directly".to_string()));
        req.reasoning = Some(ResponseReasoningConfig {
            effort: Some("none".to_string()),
            summary: None,
        });

        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let processor = ChatTemplateProcessor::with_template(
            "{% if enable_thinking %}<think>{% endif %}".to_string(),
        );
        let merged_extra_body = translated.chat_request.merged_extra_body();
        let resolved = resolve_effective_kwargs(
            &processor,
            &translated.chat_request,
            None,
            &merged_extra_body,
        );

        assert_eq!(
            resolved
                .get("enable_thinking")
                .and_then(serde_json::Value::as_bool),
            Some(false)
        );
        assert!(resolved.get("reasoning_effort").is_none());
        assert!(resolved.get("reasoning_strength").is_none());
    }

    #[test]
    fn reasoning_item_attaches_to_following_assistant_message() {
        // Issue #362: a Responses `reasoning` item is not its own turn; its
        // text rides on the parallel `reasoning` field of the next assistant
        // message so reasoning-aware chat templates can render it.
        use crate::server::types::responses_request::{
            ReasoningContentPart, ResponseInputContent, ResponseInputItem, ResponseInputRole,
        };
        let items = vec![
            ResponseInputItem::Message {
                role: ResponseInputRole::User,
                content: ResponseInputContent::Text("what is 2+2?".to_string()),
                name: None,
            },
            ResponseInputItem::Reasoning {
                content: vec![ReasoningContentPart {
                    part_type: "reasoning_text".to_string(),
                    text: "add 2 and 2".to_string(),
                }],
            },
            ResponseInputItem::Message {
                role: ResponseInputRole::Assistant,
                content: ResponseInputContent::Text("4".to_string()),
                name: None,
            },
        ];
        let req = make_request(ResponseInput::Items(items));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let msgs = &translated.chat_request.messages;
        let assistant = msgs
            .iter()
            .find(|m| matches!(m.role, Role::Assistant))
            .expect("assistant turn present");
        assert_eq!(assistant.reasoning.as_deref(), Some("add 2 and 2"));
        assert_eq!(assistant.content.text(), "4");
        let user = msgs
            .iter()
            .find(|m| matches!(m.role, Role::User))
            .expect("user turn present");
        assert_eq!(
            user.reasoning, None,
            "reasoning must not leak onto user turn"
        );
    }

    #[test]
    fn reasoning_does_not_leak_when_function_call_output_has_no_preceding_function_call() {
        // Regression for the MEDIUM bug: a Reasoning item immediately followed
        // by a FunctionCallOutput with no preceding FunctionCall (malformed
        // input) must not attach the buffered reasoning to the next assistant
        // turn. The FunctionCallOutput arm must clear pending_reasoning even
        // when the tool-call flush is skipped.
        use crate::server::types::responses_request::{
            ReasoningContentPart, ResponseInputContent, ResponseInputItem, ResponseInputRole,
        };
        let items = vec![
            ResponseInputItem::Reasoning {
                content: vec![ReasoningContentPart {
                    part_type: "reasoning_text".to_string(),
                    text: "orphaned reasoning".to_string(),
                }],
            },
            // No FunctionCall precedes this output, so pending_tool_calls is
            // empty and the flush block that would consume pending_reasoning is
            // skipped. The arm must still clear pending_reasoning.
            ResponseInputItem::FunctionCallOutput {
                call_id: "call_orphan".to_string(),
                output: ResponseToolOutput::Text("result".to_string()),
            },
            ResponseInputItem::Message {
                role: ResponseInputRole::Assistant,
                content: ResponseInputContent::Text("answer".to_string()),
                name: None,
            },
        ];
        let req = make_request(ResponseInput::Items(items));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let assistant = translated
            .chat_request
            .messages
            .iter()
            .find(|m| matches!(m.role, Role::Assistant))
            .expect("assistant turn present");
        assert_eq!(
            assistant.reasoning, None,
            "reasoning must not leak onto the assistant turn after a bare FunctionCallOutput"
        );
    }

    #[test]
    fn reasoning_attaches_to_function_call_turn_in_normal_tool_flow() {
        // Confirms the normal Reasoning -> FunctionCall -> FunctionCallOutput
        // flow is unaffected by the pending_reasoning = None fix: reasoning
        // still attaches to the function-call assistant turn, not the tool
        // turn, and the following message sees no reasoning.
        use crate::server::types::responses_request::{
            ReasoningContentPart, ResponseInputContent, ResponseInputItem, ResponseInputRole,
        };
        let items = vec![
            ResponseInputItem::Message {
                role: ResponseInputRole::User,
                content: ResponseInputContent::Text("call a tool".to_string()),
                name: None,
            },
            ResponseInputItem::Reasoning {
                content: vec![ReasoningContentPart {
                    part_type: "reasoning_text".to_string(),
                    text: "I should call do_thing".to_string(),
                }],
            },
            ResponseInputItem::FunctionCall {
                namespace: None,
                call_id: "call_1".to_string(),
                name: "do_thing".to_string(),
                arguments: "{}".to_string(),
            },
            ResponseInputItem::FunctionCallOutput {
                call_id: "call_1".to_string(),
                output: ResponseToolOutput::Text("done".to_string()),
            },
            ResponseInputItem::Message {
                role: ResponseInputRole::Assistant,
                content: ResponseInputContent::Text("all done".to_string()),
                name: None,
            },
        ];
        let req = make_request(ResponseInput::Items(items));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let msgs = &translated.chat_request.messages;

        // The function-call flush produces an assistant turn that carries the
        // reasoning; the later text assistant turn must not carry it.
        let function_call_turn = msgs
            .iter()
            .find(|m| matches!(m.role, Role::Assistant) && m.tool_calls.is_some())
            .expect("function-call assistant turn present");
        assert_eq!(
            function_call_turn.reasoning.as_deref(),
            Some("I should call do_thing"),
            "reasoning must attach to the function-call assistant turn"
        );

        let text_assistant_turn = msgs
            .iter()
            .find(|m| matches!(m.role, Role::Assistant) && m.tool_calls.is_none())
            .expect("text assistant turn present");
        assert_eq!(
            text_assistant_turn.reasoning, None,
            "reasoning must not leak onto the later text assistant turn"
        );
    }

    #[test]
    fn instructions_become_leading_system_message() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.instructions = Some("you are helpful".to_string());
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert!(matches!(
            translated.chat_request.messages[0].role,
            Role::System
        ));
        assert_eq!(
            translated.chat_request.messages[0].content.text(),
            "you are helpful"
        );
    }

    #[test]
    fn text_json_schema_format_maps_to_response_format() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.text = Some(ResponseTextConfig {
            format: Some(ResponseTextFormat::JsonSchema {
                schema: serde_json::json!({"name":"r","schema":{"type":"object"}}),
            }),
        });
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let rf = translated.chat_request.response_format.expect("set");
        assert_eq!(rf["type"], "json_schema");
    }

    #[test]
    fn store_defaults_to_true_when_omitted() {
        let req = make_request(ResponseInput::Text("hi".to_string()));
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert!(translated.effective_store);
    }

    #[test]
    fn store_false_round_trips_to_translated_request() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.store = Some(false);
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert!(!translated.effective_store);
    }

    #[test]
    fn previous_response_id_without_store_returns_400() {
        let mut req = make_request(ResponseInput::Text("turn 2".to_string()));
        req.previous_response_id = Some("resp_doesnt_exist".to_string());
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(err, ResponsesTranslateError::PreviousNotFound(_)));
    }

    #[test]
    fn conversation_string_form_records_id() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.conversation = Some(ConversationRef::Id("conv_42".to_string()));
        // Conversation referenced with an empty conversation store is
        // accepted — the translator records the id so the route can
        // append the post-completion transcript.
        let conv_store = Arc::new(ConversationStore::new(
            crate::server::conversation_store::ConversationStoreConfig::default(),
        ));
        let translated = responses_request_to_chat(&req, None, Some(&conv_store)).unwrap();
        assert_eq!(translated.conversation_id, Some("conv_42".to_string()));
    }

    #[test]
    fn conversation_referenced_without_store_returns_400() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.conversation = Some(ConversationRef::Id("conv_99".to_string()));
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::ConversationStoreDisabled(_)
        ));
    }

    #[test]
    fn namespace_flattens_only_named_functions() {
        let req: CreateResponseRequest = serde_json::from_value(serde_json::json!({
            "model":"test", "input":"hi",
            "tools":[{"type":"namespace","name":"ns","tools":[
                {"type":"function","name":"a","description":"first"},
                {"type":"other","name":"skip"}, {"type":"function","name":""},
                null, {"type":"function"}, {"type":"function","name":"b"}
            ]}]
        }))
        .unwrap();
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let tools = translated.chat_request.tools.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].function.name, "ns__a");
        assert_eq!(tools[0].function.description.as_deref(), Some("first"));
        assert_eq!(tools[1].function.name, "ns__b");
    }

    #[test]
    fn namespace_history_restores_the_flattened_chat_name() {
        let req: CreateResponseRequest = serde_json::from_value(serde_json::json!({
            "model":"test", "input":[
                {"type":"function_call","call_id":"c","namespace":"ns","name":"a","arguments":"{}"},
                {"type":"function_call_output","call_id":"c","output":"ok"}
            ]
        }))
        .unwrap();
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let calls = translated.chat_request.messages[0]
            .tool_calls
            .as_ref()
            .unwrap();
        assert_eq!(calls[0].function.name, "ns__a");
    }

    #[test]
    fn function_tool_propagates_to_chat_tools() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.tools = Some(vec![ResponseTool::Function(
            crate::server::types::responses_request::FunctionToolDefinition {
                name: "do_thing".to_string(),
                description: Some("does it".to_string()),
                parameters: Some(serde_json::json!({"type":"object"})),
                strict: None,
            },
        )]);
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        let tools = translated.chat_request.tools.expect("set");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "do_thing");
        assert_eq!(tools[0].tool_type, "function");
    }

    #[test]
    fn safety_identifier_falls_back_to_user_for_chat_user_field() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.safety_identifier = Some("sid_1".to_string());
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert_eq!(translated.chat_request.user, Some("sid_1".to_string()));
    }

    #[test]
    fn max_output_tokens_zero_is_rejected() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.max_output_tokens = Some(0);
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::MaxOutputTokensInvalid
        ));
    }

    #[test]
    fn top_logprobs_above_twenty_is_rejected() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.top_logprobs = Some(21);
        let err = responses_request_to_chat(&req, None, None).unwrap_err();
        assert!(matches!(
            err,
            ResponsesTranslateError::TopLogprobsOutOfRange
        ));

        req.top_logprobs = Some(20);
        let translated = responses_request_to_chat(&req, None, None).unwrap();
        assert_eq!(translated.chat_request.top_logprobs, Some(20));
    }

    #[test]
    fn outbound_build_includes_output_text_aggregator() {
        let mut req = make_request(ResponseInput::Text("hi".to_string()));
        req.reasoning = Some(ResponseReasoningConfig {
            effort: Some("low".to_string()),
            summary: None,
        });
        let ctx = OutboundContext {
            tool_names: None,
            timings: None,
            response_id: "resp_test".to_string(),
            model_id: "m".to_string(),
            created_at: 0.0,
            completed_at: 1.0,
            status: ResponseStatus::Completed,
            prompt_tokens: 5,
            completion_tokens: 3,
            cached_tokens: 1,
            reasoning_tokens: 0,
            text: "hello world".to_string(),
            reasoning_text: None,
            parsed_tool_calls: None,
            max_tool_calls: None,
            request: &req,
            error: None,
            incomplete_reason: None,
            finish_reason: "stop".to_string(),
        };
        let resp = build_response_object(ctx);
        assert_eq!(resp.output_text, "hello world");
        assert_eq!(resp.usage.total_tokens, 8);
        assert_eq!(
            resp.usage
                .input_tokens_details
                .as_ref()
                .map(|d| d.cached_tokens),
            Some(1)
        );
        assert_eq!(
            resp.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
            Some("low"),
            "reasoning effort must remain echoed unchanged"
        );
    }
}
