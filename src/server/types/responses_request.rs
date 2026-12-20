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

//! OpenAI Responses API request types.
//!
//! Wire shape mirrors `openai-python` `response_create_params.py`. Phase 1
//! supports the subset documented in the acceptance criteria
//! text input (string or typed item array), function tools, structured
//! output via `text.format.json_schema`, `previous_response_id` and
//! string-form `conversation` chaining, plus standard sampling overrides.
//! The built-in `mcp` tool is parsed for the server-side MCP tool loop (issue
//! #1457). Other built-in tool types (`web_search`, `file_search`,
//! `computer_use_preview`, `code_interpreter`, `image_generation`, `custom`,
//! `apply_patch`, `function_shell`) are deserialized into the [`ResponseTool::Unsupported`]
//! catch-all so the route layer can reject them with a clean 400 listing
//! the unsupported tool type rather than silently ignoring them.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::request::{FunctionDefinition, SamplingParams, ToolChoice};
pub use super::responses_input_part::{
    INPUT_FILE_UNSUPPORTED, INPUT_IMAGE_FILE_ID_UNSUPPORTED, ResponseInputPart, ResponseToolOutput,
};

/// `POST /v1/responses` request body.
///
/// Optional fields stay [`Option`] so the inbound translator can detect
/// "not supplied" and apply Responses-specific defaults (e.g. `store=true`
/// is the OpenAI default). Sampling overrides flatten through
/// [`SamplingParams`] for parity with `/v1/chat/completions`.
#[derive(Debug, Clone, Deserialize)]
pub struct CreateResponseRequest {
    /// Model identifier — must match the loaded mlxcel model alias or path.
    pub model: String,

    /// Input items or a plain string. Plain string is treated as a single
    /// user message; an array follows the typed-item discriminator in
    /// [`ResponseInputItem`].
    pub input: ResponseInput,

    /// System-like prompt prepended to the rendered conversation. Per the
    /// OpenAI rule, `instructions` from a referenced response (via
    /// `previous_response_id`) is **not** carried forward.
    #[serde(default)]
    pub instructions: Option<String>,

    /// Tool definitions. Only `{"type": "function", ...}` is accepted in
    /// Phase 1; every other variant maps to [`ResponseTool::Unsupported`].
    #[serde(default)]
    pub tools: Option<Vec<ResponseTool>>,

    /// Tool-selection strategy. Mirrors the chat-completions shape — the
    /// Responses-specific variants (`ToolChoiceMcp`, `ToolChoiceCustom`,
    /// etc.) require built-in tools that Phase 1 rejects, so the simple
    /// string/named-function form here is sufficient.
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,

    /// Whether the model may issue multiple function calls in parallel.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,

    /// Structured-output spec. Replaces chat completions' `response_format`
    /// — the JSON schema lives under `text.format.json_schema`.
    #[serde(default)]
    pub text: Option<ResponseTextConfig>,

    /// Reasoning controls. `effort` is forwarded through the shared chat
    /// template resolver and echoed back unchanged; `summary` is honoured only
    /// when the model's thinking-token budget machinery activates.
    #[serde(default)]
    pub reasoning: Option<ResponseReasoningConfig>,

    /// Conversation reference. Accepts a bare id string or
    /// `{"id": "..."}`. Mutually exclusive with `previous_response_id`.
    #[serde(default)]
    pub conversation: Option<ConversationRef>,

    /// Prior response to chain off of. Mutually exclusive with
    /// `conversation`. The translator pulls the stored response's input
    /// and output items, appends them as history, then appends the
    /// current request's input.
    #[serde(default)]
    pub previous_response_id: Option<String>,

    /// Whether the server should persist the response for later retrieval
    /// via `GET /v1/responses/:id`. Defaults to `true` per OpenAI.
    #[serde(default)]
    pub store: Option<bool>,

    /// Whether to stream the response as SSE events.
    #[serde(default)]
    pub stream: bool,

    /// Streaming options.
    #[serde(default)]
    pub stream_options: Option<ResponseStreamOptions>,

    /// Cap on generated tokens. Mirrors `max_tokens` from chat completions.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,

    /// Cap on the number of tool calls in a single response. Phase 1
    /// honours this as a soft cap by truncating the parsed function-call
    /// output items.
    #[serde(default)]
    pub max_tool_calls: Option<usize>,

    /// Truncation policy. `"auto"` is recorded but treated as `disabled`
    /// in Phase 1 — oversize inputs are rejected with a 400.
    #[serde(default)]
    pub truncation: Option<String>,

    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,

    /// Top-p nucleus sampling threshold.
    #[serde(default)]
    pub top_p: Option<f32>,

    /// Number of top log-probability alternatives to return per token.
    /// Forwarded to the chat-completions logprobs machinery.
    #[serde(default)]
    pub top_logprobs: Option<u8>,

    /// Free-form metadata. Capped at 16 entries by the route layer.
    #[serde(default)]
    pub metadata: Option<HashMap<String, String>>,

    /// Prompt-prefix cache hint.
    #[serde(default)]
    pub prompt_cache_key: Option<String>,

    /// Prompt-cache tenant salt; same contract as
    /// [`crate::server::types::request::ChatCompletionRequest::cache_salt`]
    /// (issue #4106). Never echoed back in a response.
    #[serde(
        default,
        deserialize_with = "crate::server::prompt_cache::cache_salt::deserialize_optional"
    )]
    pub cache_salt: Option<crate::server::prompt_cache::CacheSalt>,

    /// OpenAI-deprecated end-user identifier.
    #[serde(default)]
    pub user: Option<String>,

    /// New name for `user`. Either field is accepted.
    #[serde(default)]
    pub safety_identifier: Option<String>,

    /// Background mode: `true` returns a `queued` response at once and runs
    /// the generation as a detached job that `GET /v1/responses/{id}` polls.
    #[serde(default)]
    pub background: Option<bool>,

    /// Service-tier hint. Accepted but ignored.
    #[serde(default)]
    pub service_tier: Option<String>,

    /// `context_management` (issue #2397): `[{"type": "compaction",
    /// "compact_threshold": N}]` opts into automatic compaction. Kept as raw
    /// JSON so a malformed entry is a 400 from
    /// `routes::responses_auto_compact::parse_context_management`, not an
    /// extractor rejection; `None` or `[]` leaves the request unchanged.
    #[serde(default)]
    pub context_management: Option<serde_json::Value>,

    /// Sampling parameters that overlap with chat completions
    /// (`top_k`, `min_p`, repetition penalties, DRY, frequency/presence,
    /// `seed`, `stop`, `thinking_budget*`).
    #[serde(default, flatten)]
    pub sampling: SamplingParams,

    /// Root fields no other field of this request recognizes.
    ///
    /// Read only for the image geometry fields the translator carries into the
    /// chat request, so `/v1/responses` refuses them the way
    /// `/v1/chat/completions` does (#3265). Everything else stays ignored.
    #[serde(default, flatten)]
    pub extra:
        crate::server::prompt_cache::RedactCacheSalt<serde_json::Map<String, serde_json::Value>>,
}

/// `input` field discriminator: a bare string or an array of typed items.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponseInput {
    /// Bare string — treated as a single user message.
    Text(String),
    /// Array of typed input items.
    Items(Vec<ResponseInputItem>),
}

impl ResponseInput {
    /// Whether the input carries a `compaction_trigger` item anywhere (issue
    /// #2523). A trigger is only valid as the last item; this gate routes
    /// every such request into the trigger handler, which answers the
    /// misplacement with its own message instead of a rendering error.
    pub fn contains_compaction_trigger(&self) -> bool {
        matches!(
            self,
            ResponseInput::Items(items)
                if items
                    .iter()
                    .any(|item| matches!(item, ResponseInputItem::CompactionTrigger))
        )
    }

    /// Drop a terminal `compaction_trigger`, leaving the history it asks to
    /// summarize. A trigger anywhere else is an invalid request.
    pub fn strip_compaction_trigger(&mut self) -> Result<(), String> {
        let items = match self {
            ResponseInput::Text(_) => return Ok(()),
            ResponseInput::Items(items) => items,
        };
        let triggers = items
            .iter()
            .filter(|item| matches!(item, ResponseInputItem::CompactionTrigger))
            .count();
        if triggers == 0 {
            return Ok(());
        }
        // Exactly one, last: a second trigger would survive the strip and
        // reach the translator as a rendering error.
        if triggers > 1 || !matches!(items.last(), Some(ResponseInputItem::CompactionTrigger)) {
            return Err(
                "compaction_trigger must be the last input item, and appear once; the items \
                 below it are the history to summarize"
                    .to_string(),
            );
        }
        items.pop();
        Ok(())
    }

    /// Materialise the input as a vector of items so downstream code can
    /// iterate uniformly. A bare string yields a single user message.
    pub fn into_items(self) -> Vec<ResponseInputItem> {
        match self {
            ResponseInput::Text(s) => vec![ResponseInputItem::Message {
                role: ResponseInputRole::User,
                content: ResponseInputContent::Text(s),
                name: None,
            }],
            ResponseInput::Items(items) => items,
        }
    }
}

/// Conversation reference — bare id or `{id: ...}` envelope.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ConversationRef {
    /// Bare id string.
    Id(String),
    /// `{"id": "conv_..."}` form.
    Object(ConversationRefObject),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConversationRefObject {
    pub id: String,
}

impl ConversationRef {
    pub fn id(&self) -> &str {
        match self {
            ConversationRef::Id(s) => s.as_str(),
            ConversationRef::Object(o) => o.id.as_str(),
        }
    }
}

/// Typed input item — `type` discriminator. Mirrors the OpenAI
/// `ResponseInputItem` union covered by Phase 1.
///
/// An item without `type` that carries a `role` is an EasyInputMessage and
/// is read as `message`; any other untyped shape keeps the missing-`type`
/// error.
#[derive(Debug, Clone, Deserialize)]
#[serde(try_from = "serde_json::Value")]
pub enum ResponseInputItem {
    /// Plain message — content is a string or content-part array.
    Message {
        role: ResponseInputRole,
        content: ResponseInputContent,
        #[serde(default)]
        name: Option<String>,
    },
    /// Prior function call (typically rehydrated from a stored response).
    FunctionCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        call_id: String,
        name: String,
        arguments: String,
    },
    /// Result of a prior function call.
    FunctionCallOutput {
        call_id: String,
        output: ResponseToolOutput,
    },
    /// Reasoning trace from a prior turn (rehydrated). Phase 1 records
    /// the text but does not push it through the thinking-token machinery.
    Reasoning { content: Vec<ReasoningContentPart> },
    /// Compaction capsule from `POST /v1/responses/compact` (issue #2397).
    /// The translator replaces it, and every non-instruction item before
    /// it, with the capsule's summary and retained items; see
    /// [`crate::server::responses_compaction::resolve_compaction`].
    Compaction { encrypted_content: String },
    /// A prior `mcp_list_tools` output item (issue #1457). It carries no
    /// conversation content; its presence tells the tool loop the server's
    /// tools were already listed in this chain.
    McpListTools { server_label: String },
    /// A prior `mcp_call` output item: a tool call the server ran, with its
    /// result. Replayed as history, never run again.
    McpCall {
        id: String,
        server_label: String,
        name: String,
        arguments: String,
        output: Option<String>,
        error: Option<String>,
        approval_request_id: Option<String>,
    },
    /// A prior `mcp_approval_request` output item.
    McpApprovalRequest {
        id: String,
        server_label: String,
        name: String,
        arguments: String,
    },
    /// The caller's answer to an `mcp_approval_request` of the response
    /// named by `previous_response_id`.
    McpApprovalResponse {
        approval_request_id: String,
        approve: bool,
        reason: Option<String>,
    },
    /// Codex `compaction_trigger` (issue #2523): a terminal input item that
    /// asks the server to summarize the history above it instead of
    /// generating an answer. It carries no content of its own.
    CompactionTrigger,
}

/// Wire form of [`ResponseInputItem`] once `type` is known to be present.
#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TaggedInputItem {
    Message {
        role: ResponseInputRole,
        content: ResponseInputContent,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    FunctionCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        call_id: String,
        name: String,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: ResponseToolOutput,
    },
    Reasoning {
        content: Vec<ReasoningContentPart>,
    },
    Compaction {
        encrypted_content: String,
    },
    McpListTools {
        server_label: String,
    },
    McpCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        server_label: String,
        name: String,
        #[serde(default)]
        arguments: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        approval_request_id: Option<String>,
    },
    McpApprovalRequest {
        id: String,
        server_label: String,
        name: String,
        #[serde(default)]
        arguments: String,
    },
    McpApprovalResponse {
        approval_request_id: String,
        approve: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    CompactionTrigger {},
}

impl Serialize for ResponseInputItem {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        TaggedInputItem::from(self).serialize(serializer)
    }
}

impl From<&ResponseInputItem> for TaggedInputItem {
    fn from(item: &ResponseInputItem) -> Self {
        match item {
            ResponseInputItem::Message {
                role,
                content,
                name,
            } => Self::Message {
                role: *role,
                content: content.clone(),
                name: name.clone(),
            },
            ResponseInputItem::FunctionCall {
                namespace,
                call_id,
                name,
                arguments,
            } => Self::FunctionCall {
                namespace: namespace.clone(),
                call_id: call_id.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
            },
            ResponseInputItem::FunctionCallOutput { call_id, output } => Self::FunctionCallOutput {
                call_id: call_id.clone(),
                output: output.clone(),
            },
            ResponseInputItem::Reasoning { content } => Self::Reasoning {
                content: content.clone(),
            },
            ResponseInputItem::Compaction { encrypted_content } => Self::Compaction {
                encrypted_content: encrypted_content.clone(),
            },
            ResponseInputItem::McpListTools { server_label } => Self::McpListTools {
                server_label: server_label.clone(),
            },
            ResponseInputItem::McpCall {
                id,
                server_label,
                name,
                arguments,
                output,
                error,
                approval_request_id,
            } => Self::McpCall {
                id: Some(id.clone()),
                server_label: server_label.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
                output: output.clone(),
                error: error.clone().map(serde_json::Value::String),
                approval_request_id: approval_request_id.clone(),
            },
            ResponseInputItem::McpApprovalRequest {
                id,
                server_label,
                name,
                arguments,
            } => Self::McpApprovalRequest {
                id: id.clone(),
                server_label: server_label.clone(),
                name: name.clone(),
                arguments: arguments.clone(),
            },
            ResponseInputItem::McpApprovalResponse {
                approval_request_id,
                approve,
                reason,
            } => Self::McpApprovalResponse {
                approval_request_id: approval_request_id.clone(),
                approve: *approve,
                reason: reason.clone(),
            },
            ResponseInputItem::CompactionTrigger => Self::CompactionTrigger {},
        }
    }
}

impl TryFrom<serde_json::Value> for ResponseInputItem {
    type Error = serde_json::Error;

    fn try_from(mut value: serde_json::Value) -> Result<Self, Self::Error> {
        if let serde_json::Value::Object(map) = &mut value
            && !map.contains_key("type")
            && map.contains_key("role")
        {
            map.insert("type".to_string(), serde_json::json!("message"));
        }
        Ok(match serde_json::from_value::<TaggedInputItem>(value)? {
            TaggedInputItem::Message {
                role,
                content,
                name,
            } => Self::Message {
                role,
                content,
                name,
            },
            TaggedInputItem::FunctionCall {
                namespace,
                call_id,
                name,
                arguments,
            } => Self::FunctionCall {
                namespace,
                call_id,
                name,
                arguments,
            },
            TaggedInputItem::FunctionCallOutput { call_id, output } => {
                Self::FunctionCallOutput { call_id, output }
            }
            TaggedInputItem::Reasoning { content } => Self::Reasoning { content },
            TaggedInputItem::Compaction { encrypted_content } => {
                Self::Compaction { encrypted_content }
            }
            TaggedInputItem::McpListTools { server_label } => Self::McpListTools { server_label },
            TaggedInputItem::McpCall {
                id,
                server_label,
                name,
                arguments,
                output,
                error,
                approval_request_id,
            } => Self::McpCall {
                id: id.unwrap_or_else(|| format!("mcp_{}", uuid::Uuid::new_v4().simple())),
                server_label,
                name,
                arguments,
                output,
                // OpenAI has carried the error both as a string and as an
                // object; either is kept as text.
                error: error.filter(|error| !error.is_null()).map(|error| {
                    error
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| error.to_string())
                }),
                approval_request_id,
            },
            TaggedInputItem::McpApprovalRequest {
                id,
                server_label,
                name,
                arguments,
            } => Self::McpApprovalRequest {
                id,
                server_label,
                name,
                arguments,
            },
            TaggedInputItem::McpApprovalResponse {
                approval_request_id,
                approve,
                reason,
            } => Self::McpApprovalResponse {
                approval_request_id,
                approve,
                reason,
            },
            TaggedInputItem::CompactionTrigger {} => Self::CompactionTrigger,
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReasoningContentPart {
    #[serde(rename = "type", default = "default_reasoning_type")]
    pub part_type: String,
    pub text: String,
}

fn default_reasoning_type() -> String {
    "reasoning_text".to_string()
}

/// Sender of an input message item.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ResponseInputRole {
    User,
    Assistant,
    System,
    Developer,
}

/// Content of an input message — bare string or typed parts.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ResponseInputContent {
    Text(String),
    Parts(Vec<ResponseInputPart>),
}

impl ResponseInputContent {
    pub fn as_text(&self) -> String {
        match self {
            ResponseInputContent::Text(s) => s.clone(),
            ResponseInputContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ResponseInputPart::InputText { text }
                    | ResponseInputPart::Text { text }
                    | ResponseInputPart::OutputText { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

/// Client functions, grouped functions, and server-side MCP declarations.
///
/// `Unsupported` is the catch-all the route layer rejects with a clean
/// 400; the deserialiser keeps the original `type` string in
/// [`UnsupportedToolType`] so the error message can name what was sent.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseTool {
    /// `{"type": "function", "name": ..., "description": ..., "parameters": ...}`
    Function(FunctionToolDefinition),
    Namespace(NamespaceToolDefinition),
    /// `{"type": "mcp", "server_label": ...}`: tools of an MCP server the
    /// operator configured at startup, run by the server-side tool loop
    /// (issue #1457). Refused unless that loop is enabled.
    Mcp(super::responses_mcp::McpToolDefinition),
    /// Catch-all for unsupported built-in tools. The deserialiser captures
    /// the raw object so the route can echo back the offending `type`.
    #[serde(other)]
    Unsupported,
}

/// Keep the inner definitions raw for explicit validation and lossless echo.
#[derive(Debug, Clone, Deserialize)]
pub struct NamespaceToolDefinition {
    pub name: String,
    #[serde(default)]
    pub tools: serde_json::Value,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Function-tool definition. The Responses API flattens the fields under
/// the tool object directly (unlike chat completions, which nests them
/// under `{"function": {...}}`).
#[derive(Debug, Clone, Deserialize)]
pub struct FunctionToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

impl FunctionToolDefinition {
    /// Convert to the chat-completions `FunctionDefinition` shape so the
    /// existing tool-call machinery can consume it without changes.
    pub fn to_function_definition(&self) -> FunctionDefinition {
        FunctionDefinition {
            name: self.name.clone(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
        }
    }
}

/// `text` config (replaces chat completions' `response_format`).
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseTextConfig {
    #[serde(default)]
    pub format: Option<ResponseTextFormat>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseTextFormat {
    /// Plain text (no constraint).
    Text,
    /// JSON-schema constrained output. The schema payload mirrors the
    /// chat-completions shape so [`crate::server::structured`] can consume
    /// it unmodified after rehydration.
    JsonSchema {
        #[serde(flatten)]
        schema: serde_json::Value,
    },
    /// JSON-object loose mode. Not supported in Phase 1.
    #[serde(other)]
    Unsupported,
}

impl ResponseTextFormat {
    /// Re-encode this format as the `response_format` value expected by
    /// [`crate::server::structured::build_constraint_from_response_format`].
    /// Returns `None` when no constraint is needed.
    pub fn to_response_format_value(&self) -> Option<serde_json::Value> {
        match self {
            ResponseTextFormat::Text => None,
            ResponseTextFormat::JsonSchema { schema } => {
                let mut obj = serde_json::Map::new();
                obj.insert(
                    "type".to_string(),
                    serde_json::Value::String("json_schema".to_string()),
                );
                if let Some(json_schema) = schema.get("json_schema") {
                    obj.insert("json_schema".to_string(), json_schema.clone());
                } else {
                    obj.insert("json_schema".to_string(), schema.clone());
                }
                Some(serde_json::Value::Object(obj))
            }
            ResponseTextFormat::Unsupported => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponseReasoningConfig {
    /// Portable effort hint forwarded to the loaded template's reasoning
    /// controls and echoed unchanged on the response object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseStreamOptions {
    #[serde(default)]
    pub include_obfuscation: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_as_string_yields_single_user_message() {
        let req: CreateResponseRequest =
            serde_json::from_str(r#"{"model":"m","input":"hello"}"#).unwrap();
        let items = req.input.into_items();
        assert_eq!(items.len(), 1);
        match &items[0] {
            ResponseInputItem::Message { role, content, .. } => {
                assert_eq!(*role, ResponseInputRole::User);
                assert_eq!(content.as_text(), "hello");
            }
            _ => panic!("expected message"),
        }
    }

    #[test]
    fn input_as_items_round_trips() {
        let req: CreateResponseRequest = serde_json::from_str(
            r#"{
                "model":"m",
                "input":[
                    {"type":"message","role":"system","content":"sys"},
                    {"type":"message","role":"user","content":[{"type":"text","text":"u"}]}
                ]
            }"#,
        )
        .unwrap();
        let items = req.input.into_items();
        assert_eq!(items.len(), 2);
    }

    #[test]
    fn conversation_ref_accepts_string_and_object() {
        let bare: ConversationRef = serde_json::from_str(r#""conv_abc""#).unwrap();
        assert_eq!(bare.id(), "conv_abc");
        let obj: ConversationRef = serde_json::from_str(r#"{"id":"conv_xyz"}"#).unwrap();
        assert_eq!(obj.id(), "conv_xyz");
    }

    #[test]
    fn unsupported_tool_type_falls_through_to_catch_all() {
        let tool: ResponseTool = serde_json::from_str(r#"{"type":"web_search"}"#).unwrap();
        matches!(tool, ResponseTool::Unsupported);
    }

    #[test]
    fn function_tool_parses_with_parameters() {
        let tool: ResponseTool = serde_json::from_str(
            r#"{"type":"function","name":"add","parameters":{"type":"object"}}"#,
        )
        .unwrap();
        match tool {
            ResponseTool::Function(f) => {
                assert_eq!(f.name, "add");
                assert!(f.parameters.is_some());
            }
            _ => panic!("expected function tool"),
        }
    }

    #[test]
    fn text_format_json_schema_round_trips() {
        let fmt: ResponseTextFormat = serde_json::from_str(
            r#"{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object"}}}"#,
        )
        .unwrap();
        let v = fmt.to_response_format_value().expect("constraint");
        assert_eq!(v["type"], "json_schema");
        assert!(v["json_schema"]["schema"].is_object());
    }

    #[test]
    fn text_format_plain_text_yields_no_constraint() {
        let fmt: ResponseTextFormat = serde_json::from_str(r#"{"type":"text"}"#).unwrap();
        assert!(fmt.to_response_format_value().is_none());
    }
}
